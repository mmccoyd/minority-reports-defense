## gtsrb_main_trainmodels.py -- training script for CNN on GTSRB images/labels
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>,
##                     Xinyu Liu <xinyuliu@berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
For <repeats> different experiments:
  randomize the training data and save those randomized indexes,
  train and save models with <epochs> epochs.

Create models for:
  the full input images,
  all possible locations of an <obscure> by <obscure> white out area.

Log to file instead of console.

Optionally <trim> down the data set before starting.
By default, <doall> is false, so only do for a few ignore areas for testing.
By default, symlink results/gtsrb_models/models to the produced models.

Disk use:
  Each repeat takes about 2GB to save the models for all obscure areas.

Expects to run in ./code/.

After creation,
 manually symlinked saved models you like from: ./results/gtsrb_models/models.

Usage:
  Real
  code$ python3 -m gtsrb_main_trainmodels -repeats 3 -epochs 30 -doall

  Testing for making full size predict grids
  code$ python3 -m gtsrb_main_trainmodels -trim 700 -repeats 2 -epochs 50 -doall

  Debug
  code$ python3 -m gtsrb_main_trainmodels -trim 700 -repeats 2 -epochs 4

Input:
  Labeled images data
  ../data/GTSRB/Processed_Final_Training/images/

Output:
  Trained models and parameters leading to them.
  ../results/gtsrb_models/
    models: symlink to next item
    models<timestamp>_<parameters>/
      log_train.txt:  with general data
      cnn.config:  shape of data
      train.config:  trim, obscure, repeat, epochs
      models<repeat>/
        data_perm:  train/validation ratio and image id permutations
        log_train.txt:  accuracy and confidence values
        model_all_pixels:  model trained on full image
        model_if_tl_x_y:  models trained on obscured images

Train and save a CNN model on GTSRB dataset.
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
from keras import backend as K
from keras.layers import Input, Activation
from keras.models import Model
from keras.utils import plot_model
import tensorflow as tf

from config import TIME_FORMAT, RESULTS_BASE
from config import GTSRB_CNN_NAME, DEFAULT_GTSRB_MODELSBASE
#from config import DATA_PERMUTE_FILE,

from obscure_layer import ObscureLayer
from data.set_gtsrb import IM_SZ, IM_C, INPUT_SHAPE, NUM_LABELS
import data.set_gtsrb
from data.generator_gtsrb import GenFactory
import model
from model.model_gtsrb import GtsrbCNN

# Command line argument defaults
DEFAULT_TRIM = None
DEFAULT_REPEATS = 1
DEFAULT_EPOCHS = 1
DEFAULT_OBSCURE = 8
DEFAULT_SAVEBASE = os.path.join(
  DEFAULT_GTSRB_MODELSBASE,
  "models_{0.now}_trim{0.trim}_r{0.repeats}_ep{0.epochs}{all:}")

VERBOSE_TRAIN = 0 # 0 = nothing, 1: 2 + batches progress, 2: time, results.
VERBOSE_EVAL = 2

# How many pixels are skipped per iteration.
XSKIP = 1
YSKIP = 1

OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore.

# Results of each repeat.
#PERMUTE_FILE = os.path.join(MODELS_REPS_DIR, DATA_PERMUTE_FILE)
MDL_FILE = os.path.join(model._REPS_DIR, model._OBSCURE)

DEBUG = True


def confidence(_y_true, y_pred):
  """Return confidence of top output label. """
  return tf.reduce_mean(tf.reduce_max(y_pred, axis=1), name='confidence')

def run(args):
  """Train and save models for all ignore area locations. """
  # pylint: disable=too-many-locals, too-many-statements

  def train_once(rep, x_pos, y_pos, save_name=None):
  # def train_once(rep: int, x_pos: int, y_pos: int,
  #                save_name: str = None):
    """Train and save for one obscure area."""
    _timestart = time()

    # Reload initial weights
    gtsrb_cnn.load_weights('initial_weights_gtsrb_model.h5')

    # Set obscure window
    obscure_layer.set_corner((x_pos, y_pos))

    # Train model
    print('start fit generator')
    model_soft.fit_generator(
      gen_fact.train(), gen_fact.train_batches,
      validation_data=gen_fact.valid(),
      validation_steps=gen_fact.valid_batches,
      epochs=args.epochs, verbose=VERBOSE_TRAIN,)
    print('finish fit generator')

    # Save model
    if save_name is None:
      save_name = MDL_FILE.format(rep=rep, row=x_pos, col=y_pos)
    gtsrb_cnn.save_weights(save_name)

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
             v_a=val_metrics[1], v_c=val_metrics[2], time=time()-_timestart),
          flush=True)
    print(('({x:2d},{y:2d}): Train acc: {t_a:7.5f} '
           'Validation acc: {v_a:7.5f}  con: {v_c:7.5f} '
           'Took {time:5.0f} seconds').format(
             x=x_pos, y=y_pos,
             t_a=train_metrics[1],
             v_a=val_metrics[1], v_c=val_metrics[2], time=time()-_timestart),
          file=log, flush=True)
    # print(('({x:2d},{y:2d}): Train acc: {t_a:7.5f} '
    #        'Validation acc: {v_a:7.5f}  con: {v_c:7.5f} '
    #        'Took {time:5.0f} seconds').format(
    #          x=x_pos, y=y_pos,
    #          t_a=train_metrics[1],
    #          v_a=val_metrics[1], v_c=val_metrics[2], time=time()-_timestart),
    #       flush=True)

  def do_one_experiment(rep):
    """Pick dataset; train and save models."""
    # Make this experiment's models dir, start training log
    models_reps_dir = model._REPS_DIR.format(rep=rep)
    os.makedirs(models_reps_dir, exist_ok=True)
    log = stack.enter_context(
      open(os.path.join(models_reps_dir, 'log_train.txt'), 'w'))
    # stack.enter_context(redirect_stdout(log)) # fix: never exit context

    # # Randomize data, save indices
    # gen_fact.randomize()
    # with open(PERMUTE_FILE.format(rep=rep), 'w') as perm_file:
    #   gen_fact.save_ratio_perm(perm_file)

    # Train and save model with no dropout window
    print('Model with all pixels')
    obscure_layer.set_size(0)
    train_once(
      rep, 0, 0, save_name=os.path.join(models_reps_dir, model._ALL_PIXEL))

    # Set sticker ignore area
    obscure_layer.set_size(args.obscure)

    # Train and save at each obscure location
    print('Models with obscure areas')
    for x_pos in range(x_start, x_end, XSKIP):
      for y_pos in range(y_start, y_end, YSKIP):
        train_once(rep, x_pos, y_pos)

  with ExitStack() as stack:
    # Create save base dir, cd to it, print date-time to console
    args.now = datetime.datetime.now().strftime(TIME_FORMAT)
    print(args.now)
    savedir = args.savebase.format(args, all='_doall' if args.doall else '')
    os.makedirs(savedir)
    os.chdir(savedir)

    log = stack.enter_context(open('model_train_log.txt', 'w'))
    stack.enter_context(redirect_stdout(log)) # fix: never exit context
    # https://stackoverflow.com/questions/35370052/
      #is-contextlib-redirect-stdout-always-a-good-idea

    # Start/End pixel values
    x_start, x_end = 10, 15 # have at least 3x3 voting area of ignore areas
    y_start, y_end = 10, 15
    if args.doall:
      x_start, x_end = 0, IM_SZ - args.obscure + 1
      y_start, y_end = 0, IM_SZ - args.obscure + 1
    print('x start, end, y start, end: {}, {}, {}, {}'.format(
      x_start, x_end, y_start, y_end), file=log)

    # Set session for Keras
    sess = stack.enter_context(tf.Session())
    K.set_session(sess)

    # TODO use dataset like main_trainmodels

    # Get data and generator
    x_train, y_train, track_train, _x_test, _y_test, _track_test = (
      data.set_gtsrb.load_data(args.trim))
    gen_fact = GenFactory(x_train, y_train, track_train)

    # Create CNN and save weights
    gtsrb_cnn = GtsrbCNN(IM_SZ, IM_C, NUM_LABELS,
                         cnn_name=GTSRB_CNN_NAME, save=True)
    gtsrb_cnn.save_weights('initial_weights_gtsrb_model.h5')

    # Create dropout layer
    obscure_layer = ObscureLayer(sess, gen_fact.shape)

    # Model: Softmax training
    # Image -> AreaDrop -> gtsrb_cnn -> softmax
    place_img = Input(shape=gen_fact.shape, name='img')
    lay_drop = obscure_layer(place_img)
    lay = gtsrb_cnn(lay_drop)
    model_soft = Model(inputs=place_img,
                       outputs=Activation('softmax')(lay))
    model_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
                       optimizer=OPTIMIZER, metrics=['accuracy', confidence])
    # # Use code below to see layer info in gtsrb_cnn
    # after calling model_soft.summary()
    # model_soft = Model(inputs=gtsrb_cnn.inputs,
    #                    outputs=Activation('softmax')(gtsrb_cnn.outputs[0]))
    # model_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
    #                    optimizer=OPTIMIZER, metrics=['accuracy', confidence])
    model_soft.summary()

    # Init variables
    init = tf.variables_initializer(var_list=[obscure_layer.mask])
    sess.run(init)

    # Do each experiment
    for rep in range(args.repeats):
      print('experiment {}'.format(rep))
      do_one_experiment(rep)

    # Save parameters as config file for data and train
    cfg = configparser.ConfigParser()
    cfg['Data'] = {'trim': str(len(y_train)),
                   'ratio': str(gen_fact.train_ratio)}
    cfg['Train'] = {'obscure': str(args.obscure),
                    'repeats': str(args.repeats),
                    'epochs': str(args.epochs),}
    with open('train.conf', 'w') as configfile:
      cfg.write(configfile)

    # Add symlink to results
    if not args.no_symlink:
      link = os.path.join(RESULTS_BASE, model.DEFAULT_STORE_BASE)
      with contextlib.suppress(FileNotFoundError):
        os.remove(link)
      os.symlink(os.getcwd(), link)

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
