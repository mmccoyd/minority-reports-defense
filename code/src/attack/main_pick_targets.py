## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Pick and store attack targets for each repetition of (validation) images.

Input:
  Model(s) in ../../results/store_base/foo
  Predictions in store_base/preds<n>.npz

Usage:
  ```
  src$ python3 -m attack.main_pick_targets
  ```
"""

import argparse
from contextlib import ExitStack, redirect_stdout
import datetime
import os

import tensorflow as tf
import keras
from keras import backend as K
from keras.layers import Input, Activation, Multiply
from keras.models import Model
try: # import plot_model if not on server
  import pydot
  from keras.utils import plot_model
except ImportError: # otherwise define as no-op
  def plot_model(*args, **kwargs):
    pass
import numpy as np  # to set seed

from config import TIME_FORMAT, RESULTS_BASE
import data
from layer.corner import CornerLayer
from layer.sparse import SparseLayer
from layer.true import TrueLayer
import model
import attack.store_target
import prediction # for softmax of base images to pick most/least likely target
from util.tensor import _d_print


DEBUG = 0

# Command line argument defaults
START_IMAGE = 0
NUM_IMAGES = 200
IMG_SIZE = 28
OBSCURE_SIZE = 6

OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore

DEFAULT_STORE_BASE = os.path.join(RESULTS_BASE, "attack_q_{0.now}")
ELAPSED_FMT = '{:d}:{:0>2d}'

_LOG_NAME = 'targets_log.txt'

def main(args) -> None:
  """Pick and store attack targets."""
  # pylint: disable=too-many-locals,too-many-branches

  def one_experiment(rep):
    """Pick targets for one repetition."""
    print('Repeat', rep)

    # Get models
    modelstore.load_model(rep, all_pixels=True)

    # Get validation data for base images and original labels
    gen_fact = dataset.load_gen_factory(rep)
    base_images = gen_fact.get_data(gen_fact.slice_valid)
    labels = base_images.trueLab[START_IMAGE:START_IMAGE + NUM_IMAGES]
    ids = base_images.id[START_IMAGE:START_IMAGE + NUM_IMAGES]

    # Find and save predictions, miss labels, a random low prediction as target
    pred_soft = pred_store.get_pred( # Get full image softmax
      rep, prediction.Part.whole,
      all_pixel=True)[START_IMAGE:START_IMAGE + NUM_IMAGES]
    targetstore.create_rep(ids, labels, pred_soft, rep)

  with ExitStack() as stack:
    # Get timestamp, and print
    args.now = datetime.datetime.now().strftime(TIME_FORMAT)
    print(args.now)

    # Create attack storage directory and start log
    attack_base = args.attack_base.format(args)
    os.makedirs(attack_base)
    with open(os.path.join(attack_base, _LOG_NAME), 'w') as f_out:
      with redirect_stdout(f_out):

        # Log attack parameters
        print('Attack: start image {} num images {}, '.format(
          START_IMAGE, NUM_IMAGES))

        # Get dataset generator factory, model store
        dataset = data.restore_store(args.model_base)  # for images
        modelstore = model.getmodelstore(args.model_base, dataset.name)# weights
        cnn_logit = modelstore.getblankmodel(save=False) # model

        pred_store = prediction.get_store(args.model_base) # for full image pred
        targetstore = attack.store_target.PredTargetStore(attack_base) # results

        # Set session for Keras
        sess = stack.enter_context(tf.Session())
        K.set_session(sess)

        # Model: Softmax prediction
        # Image -> cnn_logit -> softmax

        # Image placeholder
        place_image = Input(shape=dataset.shape, name='image')

        # Create dummy corners and all-ones mask
        lay_true = TrueLayer()(place_image)
        # Dummy corner location
        dummy = 0
        corner_ref = CornerLayer(sess, dummy)
        corner_ref.update(True, (dummy, dummy))
        lay_corner = corner_ref(lay_true)
        # Use all ones sparse mask
        sparse_ref = SparseLayer(sess, dataset.shape, dummy)
        sparse_ref.use_mask(False)
        lay_sparse = sparse_ref(lay_corner)

        # Sparse image based on all ones mask
        sparse_image = Multiply(name='sparse_image')([place_image, lay_sparse])
        _d_print(sparse_image, 'sparse_image')

        # CNN model
        lay_logit = cnn_logit([sparse_image, lay_sparse])

        # Program model
        model_soft = Model(inputs=place_image,
                           outputs=Activation('softmax', name='softmax')
                           (lay_logit))
        model_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
                           optimizer=OPTIMIZER,
                           metrics=['accuracy'])

        plot_model(model_soft, to_file='model_plot_obscure.png',
                   show_shapes=True)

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
