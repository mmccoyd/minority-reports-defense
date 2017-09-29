## main_gridpredict.py - Predict for all obscure areas, using saved models
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Make grid of softmax predictions based on obscured input and saved models.

# Input
Predict, by models in ../results/models/, from either:
a) restored validation set from saved ratio and train/validation indexes, or
b) directory of attack images.

# Output
Store, to ../results/predicts/, a .npz file with:
- true<repeat>: np.uint8, shape: (images,)
- full_net<repeat>: np.float16 shape: (images, labels)
- grid<repeat>: np.float16 shape: (images, predict_cols, predict_rows, labels)


Usage:
  python3 -m main_gridpredict -doall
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
DEFAULT_MODELBASE = '../results/models/models'
DEFAULT_GRIDSBASE = '../results/predicts'
PREDICTION_FILE = 'grids_{0.now}_tr{trim}_rep{rep}_ep{epochs}'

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

  def pred_once(rep: int, x_pos: int, y_pos: int,
                model_file: str = None) -> np.ndarray:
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

    #num_images = gen_fact.valid_batchs * gen_fact.batch_size - unfilled end
    #assert preds.shape == (num_images, 10)
    return preds

  def config_record_array() -> np.ndarray:
    """Return config history as fields of record array."""
    return np.rec.array(
      [(cnn_logit.image_size, cnn_logit.num_channels,
        cnn_logit.num_labels,
        trim, ratio,
        cnn_logit.cnn_name,
        obscure,
        repeats, epochs,
       )],
      dtype=[
        ('image_size', 'i2'), ('image_channels', 'i1'),
        ('num_labels', 'i2'),
        ('trim', 'i2'), ('ratio', 'f8'),
        ('cnn_name', 'S10'),
        ('obscure', 'i1'),
        ('repeats', 'i2'), ('epochs', 'i2'),
      ])

  def do_one_experiment(rep) -> None:
    """Predict for one set of models. Save in dict."""
    print('Repeat', rep)

    # Load data permutation
    with open(os.path.join(args.modelbase,
                           PERM_FILE.format(rep=rep)), 'r') as perm_file:
      gen_fact.load_ratio_perm(perm_file)
    res_dict['perm{}'.format(rep)] = gen_fact.id  # save to result dict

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
    pred_cols = cnn_logit.image_size - obscure + 1
    pred_rows = cnn_logit.image_size - obscure + 1
    num_images = gen_fact.valid_batches * gen_fact.batch_size
    preds_grid = np.zeros(
      (pred_cols, pred_rows, num_images, cnn_logit.num_labels), np.float16)

    # Train and predict at each ignore location
    for x_pos in range(x_start, x_end, XSKIP):
      for y_pos in range(y_start, y_end, YSKIP):
        preds_grid[x_pos, y_pos, :, :] = pred_once(rep, x_pos, y_pos)

    # Save predictions, after moving image axis first
    preds_grid = np.moveaxis(preds_grid, 2, 0)
    assert preds_grid.shape == (
      num_images, pred_cols, pred_rows, cnn_logit.num_labels)

    res_dict['grid{}'.format(rep)] = preds_grid

  with ExitStack() as stack:
    # Get needed file objects
    cnn_file = open(os.path.join(args.modelbase, 'cnn.conf'), 'r')
    train_file = open(os.path.join(args.modelbase, 'train.conf'), 'r')

    # Load config data used in training
    train_cfg = configparser.ConfigParser()
    with train_file as in_file:
      train_cfg.read_file(in_file)
    trim = train_cfg['Data'].getint('trim')
    ratio = train_cfg['Data'].getfloat('ratio')
    repeats = train_cfg['Train'].getint('repeats')
    epochs = train_cfg['Train'].getint('epochs')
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

    # Do each experiment
    res_dict = {}
    for rep in range(repeats):
      do_one_experiment(rep)

    # Store config history
    res_dict['config'] = config_record_array()

    # Save config and predictions to file
    np.savez_compressed(
      os.path.join(DEFAULT_GRIDSBASE,
                   PREDICTION_FILE.format(args, trim=trim, rep=repeats, epochs=epochs)),
      **res_dict)
    print('Done\n')

def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(add_help=True, description=__doc__)

  parser.add_argument(
    '-modelbase', default=DEFAULT_MODELBASE,
    help="Base directory with: [data|cnn].config, models<n> dirs with models.",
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
