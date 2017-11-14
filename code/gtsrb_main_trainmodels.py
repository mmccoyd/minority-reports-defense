## gtsrb_main_trainmodels.py -- training script for CNN on GTSRB images/labels
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>,
##                     Xinyu Liu <xinyuliu@berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Train a CNN model on GTSRB dataset.
"""
import argparse
import configparser
import contextlib
from contextlib import ExitStack, redirect_stdout
import datetime
import os
from time import time
import pickle
import h5py

import keras
from keras.layers import Input, Activation
from keras.models import Model
from keras.utils import plot_model
import tensorflow as tf

from config import TIME_FORMAT
from config import CNN_NAME
from config import DEFAULT_MODELSBASE, DEFAULT_MODELS_DIR, MODELS_REPS_DIR
from config import DATA_PERMUTE_FILE, MODEL_ALL_PIXELS, MODEL_OBSCURE
from AreaDropoutLayer import AreaDropOutLayer
from gtsrb_cnn import OurCNN
from data import G_IM_SZ, G_IM_C, G_INPUT_SHAPE, G_NUM_LABELS
import data.gtsrb
from data.gtsrb_generator import GenFactory

# Command line argument defaults
DEFAULT_TRIM = None
DEFAULT_REPEATS = 1
DEFAULT_EPOCHS = 1
DEFAULT_OBSCURE = 8
DEFAULT_SAVEBASE = os.path.join(
  DEFAULT_MODELSBASE,
  "models_{0.now}_trim{0.trim}_r{0.repeats}_ep{0.epochs}{all:}")

VERBOSE_TRAIN = 0   # 0= nothing,  1: 2 + batches progress,  2: time, results
VERBOSE_EVAL = 2

# How many pixels are skipped per iteration
XSKIP = 1
YSKIP = 1

OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore

# Results of each repeat
PERMUTE_FILE = os.path.join(MODELS_REPS_DIR, DATA_PERMUTE_FILE)
MDL_FILE = os.path.join(MODELS_REPS_DIR, MODEL_OBSCURE)

DEBUG = True

def confidence(_y_true, y_pred):
  """Return confidence of top output label. """
  return tf.reduce_mean(tf.reduce_max(y_pred, axis=1), name='confidence')

def run(args):
  """Train and save models for all ignore area locations. """

  def train_once(rep, x_pos, y_pos):
    """Train and save for one obscure area."""
    # Train model
    _timestart = time()

    print('start fit generator')

    model_soft.fit_generator(
      gen_fact.train(), gen_fact.train_batches,
      validation_data=gen_fact.valid(),
      validation_steps=gen_fact.valid_batches,
      epochs=args.epochs, verbose=VERBOSE_TRAIN,)

    print('finish fit generator')

    # # Save model
    # if save_name is None:
    #   save_name = MDL_FILE.format(rep=rep, row=x_pos, col=y_pos)
    # gtsrb_cnn.save_weights(save_name)

    # For debug, log accuracies
    # assert model_soft.metrics_names[1] == 'acc'
    # assert model_soft.metrics_names[2] == 'confidence'
    train_metrics = model_soft.evaluate_generator(
      gen_fact.train(as_tuple=False), gen_fact.train_batches)
    val_metrics = model_soft.evaluate_generator(
      gen_fact.valid(as_tuple=False), gen_fact.valid_batches)
    print(('({x:2d},{y:2d}): Train acc: {t_a:7.5f} '
           'Validation acc: {v_a:7.5f}  con: {v_c:7.5f} '
           'Took {time:5.0f} seconds').format(
             x=x_pos, y=y_pos,
             t_a=train_metrics[1],
             v_a=val_metrics[1], v_c=val_metrics[2], time=time()-_timestart))

  def do_one_experiment(rep):
    """Pick dataset; train and save models."""
    # Train and save model with no dropout window
    print('Model with all pixels')
    # dropout_layer.setSize(0)
    train_once(rep, 0, 0)

  with ExitStack() as stack:
    args.now = datetime.datetime.now().strftime(TIME_FORMAT)
    print(args.now)

    if DEBUG:
      path_gen_cache = \
      '/Users/JasonLiu/research/security/area_defense/areadefense/code/gen_cache.h5'
      if os.path.isfile(path_gen_cache):
        # Get data from cache.
        h5f = h5py.File(path_gen_cache, 'r')
        x_train = h5f['x_train'][:]
        y_train = h5f['y_train'][:]
        track_train = h5f['track_train'][:]
        _x_test = h5f['x_test'][:]
        _y_test = h5f['y_test'][:]
        _track_test = h5f['track_test'][:]
        gen_fact = pickle.load(open('gen_fact.p', 'rb'))
        print('Use cached data.')
      else:
        # Get data and generator
        (x_train, y_train, track_train), (_x_test, _y_test, _track_test) \
        = data.gtsrb.load_data(args.trim)
        gen_fact = GenFactory(x_train, y_train, track_train)

        # Save GTSRB data to cache.
        h5f = h5py.File('gen_cache.h5', 'w')
        h5f.create_dataset('x_train', data=x_train)
        h5f.create_dataset('y_train', data=y_train)
        h5f.create_dataset('track_train', data=track_train)
        h5f.create_dataset('x_test', data=_x_test)
        h5f.create_dataset('y_test', data=_y_test)
        h5f.create_dataset('track_test', data=_track_test)
        h5f.close()
        pickle.dump(gen_fact, open('gen_fact.p', 'wb'))
    else:
      # Get data and generator
      (x_train, y_train, track_train), (_x_test, _y_test, _track_test) \
      = data.gtsrb.load_data(args.trim)
      gen_fact = GenFactory(x_train, y_train, track_train)

    # Create CNN and save weights
    gtsrb_cnn = OurCNN(G_IM_SZ, G_IM_C, G_NUM_LABELS, nn_name='CNN', save=True)
    # gtsrb_cnn.save_weights('initial_weights_model.h5')

    # # Create dropout layer
    # dropout_layer = AreaDropOutLayer()

    # Model: Softmax training
    # Image -> AreaDrop -> gtsrb_cnn -> softmax
    # place_img = Input(shape=G_INPUT_SHAPE, name='img')
    # lay_drop = dropout_layer(place_img)
    # lay = gtsrb_cnn(place_img)
    model_soft = Model(inputs=gtsrb_cnn.inputs,
                       outputs=Activation('softmax')(gtsrb_cnn.outputs[0]))
    model_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
                       optimizer=OPTIMIZER, metrics=['accuracy', confidence])

    model_soft.summary()

    # Do each experiment
    for rep in range(args.repeats):
      print('experiment {}'.format(rep))
      do_one_experiment(rep)

def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(
    add_help=True, description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter)

  parser.add_argument(
    '-trim', type=int, default=DEFAULT_TRIM,
    help="When to stop reading data for train/val sets. "
    "700 fast, 6000 decent,  None full data. (default: %(default)s)",
  )
  parser.add_argument(
    '-repeats', type=int, default=DEFAULT_REPEATS,
    help="Number of repetitions of experiments to find median. "
    "3 at minimum for good science, 5 is good, 10 is sufficient"
    " (default: %(default)s)",
  )
  parser.add_argument(
    '-epochs', type=int, default=DEFAULT_EPOCHS,
    help="Number of training steps. "
    "10 works, 20 good, 30-40 max for MNIST. (default: %(default)s)",
  )
  parser.add_argument(
    '-obscure', type=int, default=DEFAULT_OBSCURE,
    help="Size of obscure window. 6x6 sticker seems fun, so 8 obscure."
    " (default: %(default)s)",
  )
  parser.add_argument(
    '-savebase', default=DEFAULT_SAVEBASE,
    help="Where to save models. (default: %(default)s)",
  )
  parser.add_argument(
    '-doall', action='store_true',
    help="Predict for all obscure locations or just test code with a few."
    " (default: %(default)s)",
  )
  parser.add_argument(
    '-no-symlink', action='store_true',
    help="Do not create a symlink from <savebase>/models to the produced"
    " models dir. (default: %(default)s)",
  )

  args = parser.parse_args()
  run(args)
  print('Done trainmodels.')  # should go to console, regardless of logging.

if __name__ == '__main__':
  parse_args()

# TODO: save model (weights); dropout_layer 28x28x1 -> 48x48x3; center_paste_layer.
