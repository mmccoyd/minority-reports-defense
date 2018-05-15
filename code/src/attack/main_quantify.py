## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Measure success at finding attacks by obscure area and location.

(started as clone of main_attacks.)

Input:
  Model(s) in ../results/models/models

Usage:
  src$ python3 main_attack.py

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

from config import TIME_FORMAT
from config import RESULTS_BASE
import data
import model # to drive attack
import attack
import prediction # for softmax of base images to pick most/least likely target

from data import PARTS
from data.util import img_to_str, save_png
from layer_report import print_rates

from ncrobust.l0_attack import CarliniL0

# Command line argument defaults

START_IMAGE = 0
NUM_IMAGES = 200
IMG_SIZE = 28
OBSCURE_SIZE = 5
COL_RANGE = range(0, IMG_SIZE - OBSCURE_SIZE + 1)
ROW_RANGE = range(0, IMG_SIZE - OBSCURE_SIZE + 1)
#COL_RANGE = range(8, 18)
#ROW_RANGE = range(8, 18)

# Attack parameters
CONFIDENCE = 8   # 2->73-87% 5->98% 9-> 99.95%
INITIAL_CONST = 1e-3
LARGEST_CONST = 2e30
MAX_ITERS = 20

OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore

DEFAULT_TARGET_BASE = os.path.join(RESULTS_BASE, "attack_t")
ELAPSED_FMT = '{:d}:{:0>2d}'

DEBUG = 0
_LOG_NAME = 'quantify_log.txt'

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

  def get_all_valids(row_range, col_range, _size) -> np.ndarray:
    """Create an array of valid arrays of needed size.

    -> (num_valids, IMG_SHAPE)
    """
    valid = np.zeros((len(row_range) * len(col_range),) + dataset.shape)
    i = 0
    for row in row_range:
      for col in col_range:
        valid[i, row:row+OBSCURE_SIZE, col:col+OBSCURE_SIZE, 0] = 1
        i = i + 1

    return valid

  def run_attack(images, ids, labels, confidences, is_corrects,
                 targets, targets_hot) -> None:
    """Iterate over positions trying to find attacks for base images."""
    print('attack')

    # Prep model
    K.set_learning_phase(0)

    # Create attack
    attack = CarliniL0(sess, cnn_logit,
                       max_iterations=MAX_ITERS,
                       #abort_early=False,
                       initial_const=INITIAL_CONST,
                       largest_const=LARGEST_CONST,
                       confidence=CONFIDENCE,
                      )

    for image, id, label, conf, is_correct, target, target_hot in zip(
        images, ids, labels, confidences, is_corrects, targets, targets_hot):
      if not is_correct:
        break

      start = time.time()
      attack.CONFIDENCE = CONFIDENCE - 1

      print('\n\nNew image: id {}, label {}, confidence {:6.4f} -> '
            'target {}'.format(
        id, label, conf, target), flush=True)

      # Make valid zones for obscures. Broadcast image and targets to obscures.
      valids = get_all_valids(ROW_RANGE, COL_RANGE, OBSCURE_SIZE)
      image_clones = np.broadcast_to(image, (len(valids),) + image.shape)
      target_hot_clones = np.broadcast_to(target_hot,
                                          (len(valids),) + target_hot.shape)

      if DEBUG > 1:
        print('  Image shape', image.shape)
        print('  Image clones shape', image_clones.shape)
        print('  Valids shape', valids.shape)
        print('  Target hot clones shape', target_hot_clones.shape)
        print('', flush=True)

      for rep in range(1):
        attack.CONFIDENCE += 1
        print('Confidence target: {}'.format(attack.CONFIDENCE))

        # Attack
        stickers, logits = attack.attack_all_over(image_clones,
                                                  target_hot_clones, valids)

        # Basic info about result
        print('\nResults')
        if DEBUG > 1:
          print('  Return type ', type(stickers))
          print('  Attacks shape', stickers.shape)
          print('  Logits shape', logits.shape)
        #assert stickers.size == a_data.size, (stickers.size, a_data.size)

        attack_softmax = softmax_from_logit(logits)

        print('attack images')

        # Print success grid
        print('Success grid')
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
              sticker, id, label, OBSCURE_SIZE, row, col, target, np.max(soft))
            attackstore.save_orig(image, id, label)

            # Print L0, L2
            if False:
              diff = sticker - image
              L0 = np.sum( #pylint: disable=invalid-name
                np.all(np.abs(diff) > 0.0001, axis=2))
              # v.s. np.count_nonzero(diff)
              print("L0 {} L2? {}".format(L0, np.linalg.norm(diff, None)))

      elapsed = time.time() - start
      print('Elapsed: ' + ELAPSED_FMT.format(
        int(elapsed // 60), int(elapsed % 60)), flush=True)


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
    with attackstore.create_repetition(rep, OBSCURE_SIZE, CONFIDENCE):
      print('Repeat', rep)

      # Get models and targets
      modelstore.load_model(rep, all_pixels=True)

      # TODO get range of images used by targets, use that to get images

      # Get validation data for base images and original labels
      gen_fact = dataset.load_gen_factory(rep)
      base_images = gen_fact.get_data(gen_fact.slice_valid)
      images = base_images.image[START_IMAGE:START_IMAGE + NUM_IMAGES]
      labels = base_images.trueLab[START_IMAGE:START_IMAGE + NUM_IMAGES]
      ids = base_images.id[START_IMAGE:START_IMAGE + NUM_IMAGES]

      # Load miss labels, confidence, and targets
      preds_target = target_store.get_rep(rep)
      isCorrect = preds_target.isCorrect[:,0]

      # Only use correctly labeled images as bases
      confs = preds_target.topConf[:,0]
      targets = preds_target.aLowPred[:,0]
      targets_hot = np.eye(cnn_logit.num_labels)[targets]

      run_attack(images, ids, labels, confs, isCorrect, targets, targets_hot)

  with ExitStack() as stack:
    # Get timestamp, and print
    args.now = datetime.datetime.now().strftime(TIME_FORMAT)
    print(args.now)

    # Use target directory and start log
    with open(os.path.join(args.target_base, _LOG_NAME.format(args)), 'w') as f:
      with redirect_stdout(f):

        # Log attack parameters
        print('Attack: start image {} num images {}, '
              'row range {}, col range {}'.format(
                START_IMAGE, NUM_IMAGES, ROW_RANGE, COL_RANGE))
        print('obscure', OBSCURE_SIZE, flush=True)

        # Get data and generator factory, weights and model training info, CNN
        dataset = data.restore_store(args.model_base)  # For images
        modelstore = model.getmodelstore(args.model_base, dataset.name)# weights
        cnn_logit = modelstore.getblankmodel(save=False) # model
        pred_store = prediction.get_store(args.model_base) # for full image pred

        target_store = attack.get_target_store(args.target_base)# targets to use

        attackstore = attack.get_store(args.target_base) # results

        # Set session for Keras
        sess = stack.enter_context(tf.Session())
        K.set_session(sess)

        # Model: Softmax prediction
        # Image -> cnn_logit -> softmax
        place_img = Input(shape=cnn_logit.inputshape, name='img')
        lay_logit = cnn_logit(place_img)
        model_soft = Model(inputs=place_img,
                           outputs=Activation('softmax')(lay_logit))
        model_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
                           optimizer=OPTIMIZER,
                           metrics=['accuracy', confidence])

        # Attack each experiment's main model
        for rep in [0]: #range(train_cfg['Train'].getint('repeats')):
          one_experiment(rep)

        print('Done\n')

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

  args = parser.parse_args()
  main(args)
  print('Done, attack.')

if __name__ == '__main__':
  parse_args()
