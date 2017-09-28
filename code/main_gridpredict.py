## main_gridpredict.py - Predict for all ignore areas, using saved models
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Make softmax prediction grid from saved models.
Predict on either directory of attack images or
restored validation set from saved ratio and train/validation indexes.
Store as true label: uint8, full softmax: float16, grid softmax: float16.
Into .npz file.
"""
import argparse
import configparser
from contextlib import ExitStack, redirect_stdout
import datetime
import os
import os.path

import keras
from keras.layers import Input, Activation
from keras.models import Model
import numpy as np
import tensorflow as tf

from AreaDropoutLayer import AreaDropOutLayer
from cnn import OurCNN
import data.mnist
from data.generator import GenFactory

# Command line argument defaults
DEFAULT_MODELBASE = '../results/models'
DEFAULT_GRIDSBASE = '../results/predicts'
PREDICTION_FILE = 'pred_softmax_{0.now}'
DEFAULT_REPEATS = 1

MODEL_NAME = 'LeNet'  # Model BN is not suited for small training sets.

OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore
VERBOSE_TRAIN = 0   # 0= nothing,  1: 2 + batches progress,  2: time, results
VERBOSE_EVAL = 2

# How many pixels are skipped per iteration
XSKIP = 1
YSKIP = 1

TIME_FORMAT = "%Y%m%d_%H%M%S"  # YYYYMMDD_HHMMSS

# Results of each repeat
REPEAT_DIR = './models{rep}/'
PERM_FILE = REPEAT_DIR + "data_perm"
MDL_FILE = REPEAT_DIR + "model_ig_tl_{row}_{col}" # tl = top left

def confidence(_y_true, y_pred):
  """Return confidence of top output label."""
  return tf.reduce_mean(tf.reduce_max(y_pred, axis=1), name='confidence')

def run(args) -> None:
  """Load images. Load saved models, making predictions for each."""

  # pylint: disable=too-many-locals, too-many-statements

  def pred_once(rep: int, x_pos: int, y_pos: int, model_file: str = None):
    """Load for one ignore area and get predictions for all images."""
    # Load weights for this ignore area
    if model_file is None:
      model_file = MDL_FILE.format(rep=rep, row=x_pos, col=y_pos)
    cnn_logit.load_weights(os.path.join(args.modelbase, model_file))

    # Set appropriate dropout window
    dropout_layer.setCorner((x_pos, y_pos))

    # Get validation predictions
    my_gen, batches = (gen_fact.valid(as_tuple=True),
                       gen_fact.valid_batches)
    preds = model_soft.predict_generator(my_gen, batches)

    return preds


  with ExitStack() as stack:
    # Get needed file objects
    cnn_file = open(os.path.join(args.modelbase, 'cnn.conf'), 'r')
    train_file = open(os.path.join(args.modelbase, 'train.conf'), 'r')

    # Load config data used in training
    train_cfg = configparser.ConfigParser()
    with train_file as in_file:
      train_cfg.read_file(in_file)
    trim = train_cfg['Data'].getint('trim')
    obscure = train_cfg['Train'].getint('obscure')

    # Todo read reps

    # Copy over config files

    # Print time
    args.now = datetime.datetime.now().strftime(TIME_FORMAT)
    print(args.now)

    # Make predict dir
    os.makedirs(DEFAULT_GRIDSBASE, exist_ok=True)

    # Start log
    log = stack.enter_context(
      open(os.path.join(DEFAULT_GRIDSBASE,
                        'log_predict_{}.txt'.format(args.now)), 'w'))
    stack.enter_context(redirect_stdout(log)) # fix: never exit context

    # Create Model, with initial zero weights
    cnn_logit = OurCNN.fromconfigfile(cnn_file)

    # Start/End pixel values    # TODO read from disk
    x_start, x_end = 10, 15 # have at least 3x3 voting area of ignore areas
    y_start, y_end = 10, 15
    if args.doall:
      x_start, x_end = 0, cnn_logit.image_size - obscure + 1
      y_start, y_end = 0, cnn_logit.image_size - obscure + 1
    print('x start, end, y start, end: {}, {}, {}, {}'.format(
      x_start, x_end, y_start, y_end))

    # Get data and generator factory
    (x_train, y_train), (_x_test, _y_test) = data.mnist.load_data(trim)
    gen_fact = GenFactory(x_train, y_train)

    # Create dropout layer
    dropout_layer = AreaDropOutLayer()

    # Model: Int prediction
    # Image -> AreaDrop -> cnn_logit
    place_img = Input(shape=cnn_logit.inputshape, name='img')
    lay_drop = dropout_layer(place_img)
    lay_logit = cnn_logit(lay_drop)
    model_soft = Model(inputs=place_img,
                       outputs=Activation('softmax')(lay_logit))

    # For each rep
    res_dict = {}
    for rep in range(args.repeats):
      print('Repeat', rep)

      # Load data permutation
      with open(os.path.join(args.modelbase,
                             PERM_FILE.format(rep=rep)), 'r') as perm_file:
        gen_fact.load_ratio_perm(perm_file)

      # Save correct labels
      gen = gen_fact.valid()
      labels = []
      for _batch in range(0, gen_fact.valid_batches):
        labels.extend(next(gen)[1].tolist())
      res_dict['true{}'.format(rep)] = np.asarray(labels, dtype=np.uint8)

      # Find predictions with no dropout window
      dropout_layer.setSize(0)
      res_dict['full_net{}'.format(rep)] = pred_once(
        rep, 0, 0, model_file=(REPEAT_DIR + "/model_all_pixels").format(rep=rep)
      ).astype(np.float16)

      # Set sticker ignore area
      dropout_layer.setSize(obscure)

      # Array for predictions
      preds_grid = np.zeros(
        (cnn_logit.image_size - obscure + 1,
         cnn_logit.image_size - obscure + 1,
         gen_fact.valid_batches * gen_fact.batch_size,
         cnn_logit.num_labels), np.float16)

      # Train and predict at each ignore location
      for x_pos in range(x_start, x_end, XSKIP):
        for y_pos in range(y_start, y_end, YSKIP):
          preds_grid[x_pos, y_pos, :, :] = pred_once(rep, x_pos, y_pos)

      # Save predictions
      res_dict['grid{}'.format(rep)] = preds_grid

    np.savez_compressed(os.path.join(
      DEFAULT_GRIDSBASE, PREDICTION_FILE.format(args)), **res_dict)
    print('Done\n')

def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(add_help=True, description=__doc__)

  parser.add_argument(
    '-modelbase', default=DEFAULT_MODELBASE,
    help="Base directory with: [data|cnn].config, models<n> dirs with models.",
  )

  parser.add_argument(  # todo read from disk
    '-repeats', type=int, default=DEFAULT_REPEATS,
    help="Number of repetitions of experiments to find median. "
    "3 at minimum for good science, 5 is good, 10 is sufficient",
  )
  parser.add_argument(
    '-doall', action='store_true',
    help="Predict was for all obscure locations not just test code with a few.",
  )

  args = parser.parse_args()
  run(args)
  print('Done') # which should go to console, regardless of logging.

if __name__ == '__main__':
  parse_args()
