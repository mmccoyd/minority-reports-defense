## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>,
##                     Xinyu Liu <xinyuliu@berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Train models for gtsrb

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

Expects to run in ./code/src.

After creation,
 manually symlinked saved models you like from: ./results/gtsrb_models/models.

Usage:
  Real
  code$ python3 -m main_trainmodels_gtsrb -repeats 3 -epochs 30 -doall

  Testing for making full size predict grids
  code$ python3 -m main_trainmodels_gtsrb -trim 700 -repeats 2 -epochs 50 -doall

  Debug
  code$ python3 -m main_trainmodels_gtsrb -trim 700 -repeats 2 -epochs 4

Input:
  Labeled images data
  ../data/GTSRB/Processed_Final_Training/images/

Output:
  Trained models and parameters leading to them.
  ../results_gtsrb/gtsrb_models/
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
from functools import wraps
import os
from time import time
import pickle

import h5py
import keras
from keras import backend as K
from keras.layers import Input, Activation
from keras.models import Model
from keras.preprocessing.image import ImageDataGenerator
from keras.utils import plot_model
import tensorflow as tf

from config import TIME_FORMAT, RESULTS_BASE_GTSRB
from config import GTSRB_CNN_NAME, DEFAULT_GTSRB_MODELSBASE
#from config import DATA_PERMUTE_FILE,

from obscure_layer import ObscureLayer
from data.set_gtsrb import IM_SZ, IM_C, INPUT_SHAPE, NUM_LABELS
import data.set_gtsrb
from data.generator_gtsrb import GenFactory
import model
from model.model_gtsrb import GtsrbCNN
from model.util import confidence  # as logging metric in training

# Command line argument defaults
DEFAULT_STORE_BASE = os.path.join(
  RESULTS_BASE_GTSRB,
  "models_{0.now}_trim{0.trim}_r{0.repeats}_ep{0.epochs}{all:}")

VERBOSE_TRAIN = 2 # 0: none, 2: time, results, 1: 2 + batches progress
VERBOSE_EVAL = 2

# How many pixels are skipped per iteration.
XSKIP = 1
YSKIP = 1

OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore.

# Results of each repeat.
#PERMUTE_FILE = os.path.join(MODELS_REPS_DIR, DATA_PERMUTE_FILE)
MDL_FILE = os.path.join(model._REPS_DIR, model._OBSCURE)

DEBUG = True

def run(args):
  """Train and save models for all ignore area locations. """
  # pylint: disable=too-many-locals, too-many-statements

  def log_decorator(func):
    """Log accuracy and time to train model."""
    @wraps(func)
    def _wrapper(gen_fact, row: int, col: int, **kwargs) -> None:
      _timestart = time()
      func(gen_fact, row, col, **kwargs)
      # Log accuracies as exit
      assert model_soft.metrics_names[1] == 'acc'
      assert model_soft.metrics_names[2] == 'confidence'
      train_metrics = model_soft.evaluate_generator(
        gen_fact.gen(from_train=True, as_tuple=False),
        gen_fact.train_batches)
      val_metrics = model_soft.evaluate_generator(
        gen_fact.gen(from_train=False, as_tuple=False),
        gen_fact.valid_batches)
      print(('({row:2d},{col:2d}): Train acc: {t_a:7.5f} '
             'Validation acc: {v_a:7.5f}  con: {v_c:7.5f} '
             'Took {time:5.0f} seconds').format(
               row=row, col=col,
               t_a=train_metrics[1],
               v_a=val_metrics[1], v_c=val_metrics[2], time=time()-_timestart),
            flush=True)
    return _wrapper

  @log_decorator
  def train_once(gen_fact, row: int, col: int,
                 all_pixels: bool = False) -> None:
    """Train and save for one obscure area."""
    # Set obscure location and restore initial weights
    obscure_layer.set_corner((row, col))
    cnn_logit.restore_initialweights()

    # Create data augmentation helper
    datagen = ImageDataGenerator(
      featurewise_center=True,
      featurewise_std_normalization=True,
      rotation_range=20,
      width_shift_range=0.1,
      height_shift_range=0.1,
      horizontal_flip=False)

    # Get data
    x_train, y_train, track_train = gen_fact.get_data(from_train=True)

    # Prep data augmentor
    datagen.fit(x_train)

    # Train model
    model_soft.fit_generator(
      datagen.flow(x_train, y_train, batch_size=gen_fact.batch_size),
      gen_fact.train_batches,
      validation_data=gen_fact.gen(from_train=False),
      validation_steps=gen_fact.valid_batches,
      epochs=modelstore.epochs, verbose=VERBOSE_TRAIN,)

    # Save model
    modelstore.save_model(row=row, col=col, all_pixels=all_pixels)



  def do_one_experiment(rep):
    """Pick dataset; train and save models."""
    print('experiment {}'.format(rep))

    # Start new model repetition
    with modelstore.create_repetition(rep):

      # Get new randomized data generator
      gen_fact = dataset.new_gen_factory(rep)

      # Train and save model with no obscure area
      print('Model with all pixels')
      obscure_layer.set_size(0)
      train_once(gen_fact, 0, 0, all_pixels=True)

      # Train and save at each obscure location
      #print('Models with obscure areas')
      #for x_pos in range(x_start, x_end, XSKIP):
      #  for y_pos in range(y_start, y_end, YSKIP):
      #    train_once(rep, x_pos, y_pos)

  with ExitStack() as stack:
    # Create save base dir, cd to it, print date-time to console
    args.now = datetime.datetime.now().strftime(TIME_FORMAT)
    print(args.now)
    savedir = args.store_base.format(args, all='_doall' if args.doall else '')
    os.makedirs(savedir)
    os.chdir(savedir)

    log = stack.enter_context(open('model_train_log.txt', 'w'))
    stack.enter_context(redirect_stdout(log)) # fix: never exit context

    # Start/End pixel values  # TODO remove after add sparsity
    x_start, x_end = 10, 15 # have at least 3x3 voting area of ignore areas
    y_start, y_end = 10, 15
    if args.doall:
      x_start, x_end = 0, IM_SZ - args.obscure + 1
      y_start, y_end = 0, IM_SZ - args.obscure + 1
    print('main_train: x start, end, y start, end: {}, {}, {}, {}'.format(
      x_start, x_end, y_start, y_end), file=log)

    # Set session for Keras
    sess = stack.enter_context(tf.Session())
    K.set_session(sess)

    # Get dataset generator factory, model store, and cnn
    dataset = data.get_store('.', args.dataset, trim=args.trim)
    modelstore = model.getmodelstore('.', dataset.name,
                                     args.repeats, args.obscure, args.epochs)
    cnn_logit = modelstore.getblankmodel()

    # Create obscure layer
    obscure_layer = ObscureLayer(sess, dataset.shape)

    # Model: Softmax training
    # Image -> Obscure -> cnn_logit -> softmax
    place_img = Input(shape=dataset.shape, name='img')
    lay_obscure = obscure_layer(place_img)
    lay_logit = cnn_logit(lay_obscure)
    model_soft = Model(inputs=place_img,
                       outputs=Activation('softmax')(lay_logit))
    model_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
                       optimizer=OPTIMIZER, metrics=['accuracy', confidence])
    # # Use code below to see layer info in gtsrb_cnn
    # after calling model_soft.summary()
    # model_soft = Model(inputs=gtsrb_cnn.inputs,
    #                    outputs=Activation('softmax')(gtsrb_cnn.outputs[0]))
    # model_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
    #                    optimizer=OPTIMIZER, metrics=['accuracy', confidence])
    model_soft.summary()

    # Init tensorflow variables
    init = tf.variables_initializer(var_list=[obscure_layer.mask])
    sess.run(init)

    # Do each experiment
    for rep in range(args.repeats):
      do_one_experiment(rep)

    # Add symlink to results
    if not args.no_symlink:
      link = os.path.join(RESULTS_BASE_GTSRB, model.DEFAULT_STORE_BASE)
      with contextlib.suppress(FileNotFoundError):
        os.remove(link)
      os.symlink(os.getcwd(), link)

    cnn_logit.cleanup()
    print('Done.')

def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(
    add_help=True, description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter)

  # dataset name hardcoded below

  parser.add_argument(
    '-trim', type=int, default=model.DEFAULT_TRIM_GTSRB,
    help="When to stop reading data for train/val sets. "
    "700 fast, 6000 decent,  None full data. (default: %(default)s)",
  )
  parser.add_argument(
    '-repeats', type=int, default=model.DEFAULT_REPEATS,
    help="Number of repetitions of experiments to find median. "
    "3 at minimum for good science, 5 is good, 10 is sufficient"
    " (default: %(default)s)",
  )
  parser.add_argument(
    '-epochs', type=int, default=model.DEFAULT_EPOCHS,
    help="Number of training steps. "
    "10 works, 20 good, 30-40 max for MNIST. (default: %(default)s)",
  )
  parser.add_argument(
    '-obscure', type=int, default=model.DEFAULT_OBSCURE_GTSRB,
    help="Size of obscure window. 6x6 sticker seems fun, so 8 obscure."
    " (default: %(default)s)",
  )
  parser.add_argument(
    '-store_base', default=DEFAULT_STORE_BASE,
    help="Where to save experiment (models and datasets). "
         "(default: %(default)s)",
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
  args.dataset = 'GTSRB'
  run(args)
  print('Done trainmodels.')  # should go to console, regardless of logging.

if __name__ == '__main__':
  parse_args()
