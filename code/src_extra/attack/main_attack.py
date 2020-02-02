## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Attack non-secured model.
Load and attack saved CNN using modified Carline L0 attack.
Attack is limited to small area.
From gen_fact Uses validation images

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
import attack
import prediction # for softmax of base images to pick most/least likely target

from data import PARTS
from data.util import img_to_str, save_png
from layer_report import print_rates

from ncrobust.l0_attack import CarliniL0

# Command line argument defaults

START_IMAGE = 600
NUM_IMAGES = 1200
OBSCURE_SIZE = 6
COL_RANGE = range(12, 18)
ROW_RANGE = range(7, 12)
# Attack parameters
CONFIDENCE = 8   # 2->73-87% 5->98% 9-> 99.95%
INITIAL_CONST = 1e-3
LARGEST_CONST = 2e30
MAX_ITERS = 20

OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore

DEFAULT_STORE_BASE = os.path.join(RESULTS_BASE, "attack_{0.now}")

def softmax_from_logit(logit): # -> [[.. .. ..]]
  """Compute softmax for scores in logit.
  logits can be one set [., ., ...] or several [[., ., ., ...]]
  return has same shape as input
  """
  e_logit = np.exp(logit - logit.max(axis=-1, keepdims=True))
  return e_logit / e_logit.sum(axis=-1, keepdims=True)

def confidence(_y_true, y_pred):
  """Return confidence of top output label."""
  return tf.reduce_mean(tf.reduce_max(y_pred, axis=1), name='confidence')

def main(args) -> None:
  """Attack CNN loaded from file."""
  # pylint: disable=too-many-locals,too-many-branches

  def get_valid(row, col, _size) -> np.ndarray:
    """Create a valid array of needed size."""
    valid = np.zeros((1,) + dataset.shape)
    valid[0, row:row+OBSCURE_SIZE, col:col+OBSCURE_SIZE, 0] = 1

    # Print array of valid change pixels as reference
    print("valid array\n", img_to_str(valid-0.5))
    return valid

  def run_attack(images, labels, ids, targets, targets_hot) -> None:
    """Iterate over positions to find target attacks for base images."""
    print('attack')

    # Prep model
    K.set_learning_phase(0)

    # Create attack
    attack_cw = CarliniL0(sess, cnn_logit,
                          max_iterations=MAX_ITERS,
                          #abort_early=False,
                          initial_const=INITIAL_CONST,
                          largest_const=LARGEST_CONST,
                          confidence=CONFIDENCE,
                          )

    for row in ROW_RANGE:
      for col in COL_RANGE:
        print('\n\nrow {} col {}'.format(row, col), flush=True)
        valid = get_valid(row, col, OBSCURE_SIZE)

        # Attack
        stickers, logits = attack_cw.attack(images, targets_hot, valid)

        # Basic info about result
        print('Return type ', type(stickers))
        print('Attacks shape', stickers.shape)
        print('Logits shape', logits.shape)
        #assert stickers.size == a_data.size, (stickers.size, a_data.size)

        attack_softmax = softmax_from_logit(logits)

        # Check for success
        print('attack images')
        still_need_attack = np.ones(images.shape[0], dtype=bool)
        for i, (orig, o_lab, t_lab, sticker, soft, id_) in enumerate(zip(
            images, labels, targets, stickers, attack_softmax, ids)):
          #att_img, att_score = attack   BUG restore

          print(('\nImage {} '
                 'true: {} target {} classified as {} '
                 'confidence {:6.4f}').format(
                   i,
                   o_lab, t_lab, np.argmax(soft),
                   np.max(soft)))

          # If any pixel is non-zero, print attack image
          if sticker.any():
            print('Attack image\n{}'.format(img_to_str(orig, sticker)))

            # Save images, attack and original
            attackstore.save_attack(
              sticker, id_, o_lab, OBSCURE_SIZE, row, col, t_lab, np.max(soft))
            attackstore.save_orig(orig, id_, o_lab)

            # Mark as not need attack
            still_need_attack[i] = False

            # Print L0, L2
            diff = sticker - orig
            L0 = np.sum( #pylint: disable=invalid-name
              np.all(np.abs(diff) > 0.0001, axis=2))
            # v.s. np.count_nonzero(diff)
            print("L0 {} L2? {}".format(L0, np.linalg.norm(diff, None)))

        # Trim from images those already found attack images for TODO structured
        images = images[still_need_attack]
        labels = labels[still_need_attack]
        ids = ids[still_need_attack]
        targets = targets[still_need_attack]
        targets_hot = targets_hot[still_need_attack]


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
    with attackstore.create_repetition(rep):
      print('Repeat', rep)

      # Get experiment's data and models
      gen_fact = dataset.load_gen_factory(rep)
      modelstore.load_model(rep, all_pixels=True)

      # Get validation data: images and original labels
      base_images = gen_fact.get_data(gen_fact.slice_valid)
      images = base_images.image[START_IMAGE:START_IMAGE + NUM_IMAGES]
      labels = base_images.trueLab[START_IMAGE:START_IMAGE + NUM_IMAGES]
      ids = base_images.id[START_IMAGE:START_IMAGE + NUM_IMAGES]

      # Get all_pixel softmax
      pred_soft = pred_store.get_pred(
        rep, prediction.Part.valid,
        all_pixel=True)[START_IMAGE:START_IMAGE + NUM_IMAGES]

      # Find miss labels and find labels likely and unlikely
      pred_ends = attack.util_attack.most_and_least(ids, labels, pred_soft)
      attack.util_attack.save(pred_ends, os.path.join(
        attack_base, attack._PRED_RANGE_FILE.format(rep=rep)))

      # Trim to correct original labels
      images = images[pred_ends.isCorrect]
      labels = labels[pred_ends.isCorrect]
      ids = ids[pred_ends.isCorrect]
      pred_ends = pred_ends[pred_ends.isCorrect]

      # Use a less likely label as attack target
      targets = pred_ends.aLowPred
      targets_hot = np.eye(cnn_logit.num_labels)[targets]

      run_attack(images, labels, ids, targets, targets_hot)

  with ExitStack() as stack:
    # Get timestamp, and print
    args.now = datetime.datetime.now().strftime(TIME_FORMAT)
    print(args.now)

    # Create storage directory and start log
    attack_base = args.attack_base.format(args)
    os.makedirs(attack_base)
    with open(os.path.join(attack_base, 'log.txt'), 'w') as f:
      with redirect_stdout(f):

        # Log attack parameters
        print('Attack: start image {} num images {}, '
              'row range {}, col range {}'.format(
                START_IMAGE, NUM_IMAGES, ROW_RANGE, COL_RANGE))
        print('obscure', OBSCURE_SIZE, flush=True)

        # Get data and generator factory, models and model training info, CNN
        dataset = data.restore_store(args.model_base)
        modelstore = model.getmodelstore(args.model_base, dataset.name)
        cnn_logit = modelstore.getblankmodel(save=False)

        pred_store = prediction.get_store(args.model_base)
        attackstore = attack.get_store(attack_base)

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
    help="Base directory with: [data|cnn].config, models<n> dirs with models. "
         "(default: %(default)s)",
  )
  parser.add_argument(
    '-attack_base', default=DEFAULT_STORE_BASE,
    help="Base directory with experiment (attacks and predictions). "
         "(default: %(default)s)",
  )

  args = parser.parse_args()
  main(args)
  print('Done, attack.')

if __name__ == '__main__':
  parse_args()
