## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Pick attack targets for this test of (validation) images, and store.

Input:
  Model(s) in ../../results/store_base/foo

Usage:
  src$ python3 -m attack.main_targets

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
import attack.preds_target
import prediction # for softmax of base images to pick most/least likely target

from data import PARTS
from data.util import img_to_str, save_png
from layer_report import print_rates

from ncrobust.l0_attack import CarliniL0

DEBUG = 0

# Command line argument defaults

START_IMAGE = 0
NUM_IMAGES = 200
IMG_SIZE = 28
OBSCURE_SIZE = 6

OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore

DEFAULT_STORE_BASE = os.path.join(RESULTS_BASE, "attack_q_{0.now}")
ELAPSED_FMT = '{:d}:{:0>2d}'

def main(args) -> None:
  """Pick and store attack targets."""
  # pylint: disable=too-many-locals,too-many-branches

  def one_experiment(rep):
    """Use one experiment's model.

    Base images drawn from validation set.
    """
    if True: #with attackstore.create_repetition(rep):
      print('Repeat', rep)

      # Get models
      modelstore.load_model(rep, all_pixels=True)

      # Get validation data for base images and original labels
      gen_fact = dataset.load_gen_factory(rep)
      base_images = gen_fact.get_data(gen_fact.slice_valid)
      images = base_images.image[START_IMAGE:START_IMAGE + NUM_IMAGES]
      labels = base_images.trueLab[START_IMAGE:START_IMAGE + NUM_IMAGES]
      ids = base_images.id[START_IMAGE:START_IMAGE + NUM_IMAGES]

      # Find and save predictions, miss labels, a random low prediction
      pred_soft = pred_store.get_pred( # Get full image softmax
        rep, prediction.Part.valid,
        all_pixel=True)[START_IMAGE:START_IMAGE + NUM_IMAGES]
      pred_ends = targetstore.create_rep(ids, labels, pred_soft, rep)

      # Only use correctly labeled images as bases
      # images = images[pred_ends.isCorrect]
      # labels = labels[pred_ends.isCorrect]
      # confs = np.max(pred_soft[pred_ends.isCorrect], axis=1)
      # ids = ids[pred_ends.isCorrect]
      # pred_ends = pred_ends[pred_ends.isCorrect]

      # Use a less likely label as attack target
      # targets = pred_ends.aLowPred
      # targets_hot = np.eye(cnn_logit.num_labels)[targets]

      # for i in range(len(targets)):
      #   print('{id} {target}'.format(
      #     id=ids[i], target=targets[i]))

  with ExitStack() as stack:
    # Get timestamp, and print
    args.now = datetime.datetime.now().strftime(TIME_FORMAT)
    print(args.now)

    # Create attack storage directory and start log
    attack_base = args.attack_base.format(args)
    os.makedirs(attack_base)
    with open(os.path.join(attack_base, 'targets_log.txt'), 'w') as f:
      with redirect_stdout(f):

        # Log attack parameters
        print('Attack: start image {} num images {}, '.format(
                START_IMAGE, NUM_IMAGES))

        # Get data and generator factory, models and model training info, CNN
        dataset = data.restore_store(args.model_base)  # for images
        modelstore = model.getmodelstore(args.model_base, dataset.name) # models
        cnn_logit = modelstore.getblankmodel(save=False)
        pred_store = prediction.get_store(args.model_base) # for full image pred
        #attackstore = attack.get_store(attack_base)
        targetstore = attack.preds_target.PredTargetStore(attack_base)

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
                           metrics=['accuracy'])

        # Pick targets for each experiment's data
        for rep in range(modelstore.repeats):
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
    help="Base directory with models. "
         "To get images and make predictions. "
         "(default: %(default)s)",
  )
  parser.add_argument(
    '-attack_base', default=DEFAULT_STORE_BASE,
    help="Directory format string for experiment (attacks and predictions). "
         "To store selected targets. "
         "(default: %(default)s)",
  )

  args = parser.parse_args()
  main(args)
  print('Done, attack.')

if __name__ == '__main__':
  parse_args()
