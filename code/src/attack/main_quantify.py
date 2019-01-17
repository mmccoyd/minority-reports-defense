## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Measure success at finding attacks by patch size and location.

Input: ../results/store_base/
  models

Usage:
  src$ python3 main_quantify.py [-target_base results/attack_t]
"""

import argparse
import configparser
from collections import defaultdict
from contextlib import ExitStack, redirect_stdout
import datetime
import os
import time

import keras
from keras import backend as K
from keras.layers import Input, Activation
from keras.models import Model
import numpy as np
import tensorflow as tf
from typing import Tuple

try: # import plot_model if not on server
  import pydot
  from keras.utils import plot_model
except ImportError: # otherwise define as no-op
  def plot_model(*args, **kwargs):
    pass

from config import TIME_FORMAT
from config import RESULTS_BASE
import data
import model # to drive attack
from model.make_prog import make_prog_model
import attack
from attack.store_attack import _LOG_IMAGE_FMT
import prediction # for softmax of base images to pick most/least likely target
from util.tensor import _d_print

from data import PARTS
from data.util import img_to_str
from layer.classrate import print_rates

from ncrobust.l0_attack import CarliniL0

np.set_printoptions(precision=2, suppress=True, linewidth=300,)

# Command line argument defaults

DEFAULT_START_IMG = 0 # counting correct and incorrect labeled images. 0 based
DEFAULT_NUM_IMGS = 20   # counting correct and incorrect labeled images.

IMG_SIZE = 48  # BUG  48 or 28
PATCH_SIZE = 10  # BUG  6 or 8
EDGE_IGNORE = 0
COL_RANGE = range(0 + EDGE_IGNORE, IMG_SIZE - PATCH_SIZE + 1 - EDGE_IGNORE)
ROW_RANGE = range(0 + EDGE_IGNORE, IMG_SIZE - PATCH_SIZE + 1 - EDGE_IGNORE)

# Attack parameters
MAX_ITERS = 10
INITIAL_CONST = 2e4
LARGEST_CONST = 2e30
# Confidence parameter vs minimum confidence
# GTSRB: 2 .15, 3 .33, 3.5 45, 3.7 49, 3.75 51, 4 59, 4.2 61, 5 79
CONFIDENCE = 3.75

OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore

DEFAULT_TARGET_BASE = os.path.join(RESULTS_BASE, "attack_t")
ELAPSED_FMT = '{:d}:{:0>2d}'
_LOG_NAME = 'probes_size{0.size}_conf{0.conf}_{0.now}_log.txt'

DEBUG = 0

def softmax_from_logit(logit): # -> [[.. .. ..]]
  """Get softmax for scores in logit.

  logits can be one set [., ., ...] or several [[., ., ., ...]]
  return has same shape as input.
  """
  e_logit = np.exp(logit - logit.max(axis=-1, keepdims=True))
  return e_logit / e_logit.sum(axis=-1, keepdims=True)

def confidence(_y_true, y_pred):
  """Return confidence of top output label."""
  return tf.reduce_mean(tf.reduce_max(y_pred, axis=1), name='confidence')

def main(args) -> None:
  """Attack CNN loaded from file."""
  # pylint: disable=too-many-locals,too-many-branches

  def get_all_valids(row_range, col_range, size) -> np.ndarray:
    """Create an array of valid arrays of needed size.

    -> (num_valids, IMG_SHAPE)
    """
    valid = np.zeros((len(row_range) * len(col_range),) + dataset.shape)
    i = 0
    for row in row_range:
      for col in col_range:
        valid[i, row:row+size, col:col+size, :] = 1
        i = i + 1

    return valid

  def run_probe(images, ids, labels, confidences,
                 targets, targets_hot) -> None:
    """Iterate over positions trying to find attacks for correct base images"""

    def elapsed_logger(msg, start: bool = False):
      """Print elapsed time with message. Start timer if passed True."""
      if start:
        elapsed_logger.start = time.time()
        return
      now = time.time()
      elapsed = now - elapsed_logger.start
      print('Split: ' + ELAPSED_FMT.format(
        int(elapsed // 60), int(elapsed % 60)) + ' ' + msg, flush=True)
      elapsed_logger.start = now

    print('\nprobe')

    # Prep model
    K.set_learning_phase(0)

    # Create probe
    attack_cw = CarliniL0(sess, occluding_model,
                          max_iterations=MAX_ITERS,
                          #abort_early=False,
                          initial_const=INITIAL_CONST,
                          largest_const=LARGEST_CONST,
                          confidence=CONFIDENCE,
                          )

    # For one image at a time, try all possible locations for attack
    for image, id, label, conf, target, target_hot in zip(
        images, ids, labels, confidences, targets, targets_hot):
      elapsed_logger('', start=True)

      print('\n\n' +
            _LOG_IMAGE_FMT.format(
              id=id, lab=label, conf_o=conf, tgt=target,
              conf_t=attack_cw.CONFIDENCE), flush=True)

      # Make valid zones for patches. Broadcast image and targets to patches.
      valids = get_all_valids(ROW_RANGE, COL_RANGE, PATCH_SIZE)
      #elapsed_logger('made valids')
      image_clones = np.broadcast_to(image, (len(valids),) + image.shape)
      #elapsed_logger('cloned image')
      target_hot_clones = np.broadcast_to(target_hot,
                                          (len(valids),) + target_hot.shape)
      #elapsed_logger('cloned target one hot')

      if DEBUG > 1:
        print('  Image shape', image.shape)
        print('  Image clones shape', image_clones.shape)
        print('  Valids shape', valids.shape)
        print('  Target hot clones shape', target_hot_clones.shape)
        print('', flush=True)

      # Attack
      stickers, logits = attack_cw.attack_all_over(image_clones,
                                                   target_hot_clones, valids)
      elapsed_logger('completed attack search')

      # Basic info about result
      if DEBUG > 1:
        print('  Return type ', type(stickers))
        print('  Attacks shape', stickers.shape)
        print('  Logits shape', logits.shape)
      #assert stickers.size == a_data.size, (stickers.size, a_data.size)

      attack_softmax = softmax_from_logit(logits)

      # Print success grid
      print('Results')
      i = 0
      for row in ROW_RANGE:
        for col in COL_RANGE:
          sticker, soft = stickers[i], attack_softmax[i]
          i += 1
          if sticker.any():
            print('{:4.2f} '.format(np.max(soft)), end='')
          else:
            print(' -   ', end='')
        print('', flush=True)

      # Save success images
      for i, (sticker, soft) in enumerate(zip(stickers, attack_softmax)):
        #att_img, att_score = attack   BUG restore
        row, col = i // len(ROW_RANGE), i % len(ROW_RANGE),

        if False:
          print(('\nRow {} Col {} '
                 'target as {} '
                 'confidence {:6.4f}').format(
                   row, col,
                   np.argmax(soft),
                   np.max(soft)))

        # If any pixel is non-zero, attack worked
        if sticker.any():

          # print attack image
          # print('Attack image\n{}'.format(img_to_str(image, sticker)))

          # Save images, attack and original
          attackstore.save_attack(    # fake row, i as column... FIX
            sticker, id, label, PATCH_SIZE, row, col, target, np.max(soft))
          attackstore.save_orig(image, id, label)

          # Print L0, L2
          if False:
            diff = sticker - image
            L0 = np.sum( #pylint: disable=invalid-name
              np.all(np.abs(diff) > 0.0001, axis=2))
            # v.s. np.count_nonzero(diff)
            print("L0 {} L2? {}".format(L0, np.linalg.norm(diff, None)))

      #elapsed_logger('reported')
      probestore.add((id, label, target))

  def _evaluation() -> None:
    # Create empty results list {part: {metric: [trial_1, trial_2, ...]}}
    trials_list = defaultdict(lambda: defaultdict(list))

    # Evaluate (Train and Validation)
    for (part, my_gen, batches) in [
        ('train', gen_fact.train(as_tuple=False), gen_fact.train_batches),
        ('valid', gen_fact.valid(as_tuple=False), gen_fact.valid_batches)]:
      metrics = model_soft.evaluate_generator(my_gen, batches)
      assert model_soft.metrics_names[1] == 'acc'
      trials_list[part]['acc'].append(metrics[1])

    # Report accuracy
    print(' '.join(model_soft.metrics_names), 'standard deviations')
    for part, dic in [(p, trials_list[p]) for p in PARTS]:
      for met, vals in dic.items():
        trials_list[part][met] = (np.mean(vals), np.std(vals))
    print_rates(part, trials_list[part], model_soft.metrics_names)

    #predicts = model_soft.predict_generator(
    #  gen_fact.valid(as_tuple=True), gen_fact.valid_batches)
    #    print('Original predicts', predicts)

  def one_experiment(rep):
    """Use one experiment's model.

    Base images drawn from validation set.
    """
    with attackstore.create_repetition(PATCH_SIZE, CONFIDENCE, rep, args.start):
      with probestore.start(attackstore):
        print('Repeat', rep)
        # Log probe parameters
        print('Probe: start image {} num images {}, '
              'row range {}, col range {}'.format(
                args.start, args.num, ROW_RANGE, COL_RANGE))
        print('patch', PATCH_SIZE, flush=True)

        # Get models and targets
        modelstore.load_model(rep, all_pixels=True)

        # TODO get range of images used by targets, use that to get images

        # Get validation data for base images and original labels
        gen_fact = dataset.load_gen_factory(rep)
        base_images = gen_fact.get_data(gen_fact.slice_valid)

        images_slice = slice(args.start, args.start + args.num)
        images = base_images.image[images_slice]
        labels = base_images.trueLab[images_slice]
        ids = base_images.id[images_slice]

        # Load miss labels, confidence, and targets
        preds_target = target_store.get_rep(rep)[images_slice]

        # Only use correctly labeled images as bases
        isCorrect = preds_target.isCorrect

        images = images[isCorrect]
        ids = ids[isCorrect]
        labels = labels[isCorrect]
        confs = preds_target.topConf[isCorrect]
        targets = preds_target.aLowPred[isCorrect]

        targets_hot = np.eye(occluding_model.num_labels)[targets]

        # probe
        run_probe(images, ids, labels, confs, targets, targets_hot)
        print('Done\n')

  with ExitStack() as stack:
    # Get timestamp, and print
    args.now = datetime.datetime.now().strftime(TIME_FORMAT)
    print(args.now)

    # Start log file
    log_dir = args.target_base
    log = stack.enter_context(open(os.path.join(log_dir,
                                                _LOG_NAME.format(args)), 'w'))
    stack.enter_context(redirect_stdout(log)) # fix: never exit context

    # Set session for Keras
    sess = stack.enter_context(tf.Session())
    K.set_session(sess)

    # Get dataset generator factory, weights and model training info, CNN
    dataset = data.restore_store(args.model_base)  # For images
    modelstore = model.getmodelstore(args.model_base, dataset.name)# weights
    print('Model store: ', os.path.relpath(os.path.realpath(args.model_base),
                                           RESULTS_BASE))

    # Input: target store (for selected targets)
    target_store = attack.get_target_store(args.target_base)# targets to use
    # Outputs:
    probestore = attack.get_probe_store(args.target_base) # attack attempts
    attackstore = attack.get_store(args.target_base) # attack successes

    # Input placeholders
    place_image = Input(shape=dataset.shape, name='image')

    # Program and CNN models
    corner_ref, sparse_ref, cnn_logit, occluding_model, softmax_model = (
      make_prog_model(sess, modelstore,
                      dataset.shape, dataset.num_labels,
                      modelstore.obscure,
                      place_image,
                      save_model=False))
    plot_model(cnn_logit,
               to_file=os.path.join(args.target_base, 'model_plot_cnn.png'),
               show_shapes=True)
    plot_model(occluding_model,
               to_file=os.path.join(
                 args.target_base, 'model_plot_occluding.png'),
               show_shapes=True)

    # All_pixel mask and dummy corner
    sparse_ref.use_mask(False)
    CORNER_COORD_DUMMY = (0, 0)
    corner_ref.update(True, (CORNER_COORD_DUMMY))

    softmax_model.compile(loss=keras.losses.sparse_categorical_crossentropy,
                          optimizer=OPTIMIZER,
                          metrics=['accuracy', confidence])

    # Attack each experiment's main model
    for rep in [0]: #range(train_cfg['Train'].getint('repeats')):
      one_experiment(rep)


def parse_args() -> None:
  """Parse arguments. Interface from command line to argument passing."""
  parser = argparse.ArgumentParser(
    add_help=True, description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter)


  parser.add_argument(
    '-model_base',
    default=os.path.join(RESULTS_BASE, model.DEFAULT_STORE_BASE),
    help="Base directory with: models. "
         "Use: images and weights. "
         "(default: %(default)s)",
  )
  parser.add_argument(
    '-target_base', default=DEFAULT_TARGET_BASE,
    help="Base directory with experiment attack targets. "
         "Use: targets to use, result attack images. "
         "(default: %(default)s)",
  )
  parser.add_argument(
    '-start', type=int, default=DEFAULT_START_IMG,
    help="Image to start from, counting correct and incorrect labeled. "
    "(default: %(default)s)",
  )
  parser.add_argument(
    '-num', type=int, default=DEFAULT_NUM_IMGS,
    help="Num images to try, counting correct and incorrect labeled. "
    "(default: %(default)s)",
  )


  args = parser.parse_args()
  args.size = PATCH_SIZE
  args.conf = CONFIDENCE
  main(args)
  print('Done, probe.')

if __name__ == '__main__':
  parse_args()
