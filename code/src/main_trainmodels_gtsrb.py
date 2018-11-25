## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>,
##                     Xinyu Liu <xinyuliu@berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Train two models: all-pixel and sparse, for GTSRB.

For <repeats> different experiments:
  randomize the training data and save those randomized indexes,
  train and save models with <epochs> epochs.

Create models for:
  images with all pixels visible
  random <obscure> sided square grayed out

Log to file instead of console.

Optionally <trim> down the data set before starting.
By default, symlink results/gtsrb_models/models to the produced models.

Disk use:
  Each repeat takes about 2GB to save the models for all obscure areas.

Expects to run in ./code/src.

After creation,
 manually symlinked saved models you like from: ./results/gtsrb_models/models.

# Examples
````
  Debug:
  src$ python3 -m main_trainmodels_gtsrb

  Real:
  src$ python3 -m main_trainmodels_gtsrb -repeats 3 -epochs 30

  Testing: for making predict grids  (4 minutes on laptop)
  src$ python3 -m main_trainmodels_gtsrb -repeats 2 -epochs 10 -trim 1000
````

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
from contextlib import ExitStack, redirect_stdout, suppress
import datetime
from functools import wraps
import os
import random
from time import time
from typing import Tuple

import tensorflow as tf
tf.set_random_seed(0)
import keras
from keras import backend as K
from keras.callbacks import TensorBoard
from keras.layers import Input, Activation, Multiply
from keras.models import Model
from keras.preprocessing.image import ImageDataGenerator
import numpy as np

try: # import plot_model if not on server
  import pydot
  from keras.utils import plot_model
except ImportError: # otherwise define as no-op
  def plot_model(*args, **kwargs):
    pass

from config import TIME_FORMAT, RESULTS_BASE

import data
import model
from model.make_prog import make_prog_model
from model.util import confidence  # as logging metric in training
from util.tensor import _d_print


# Command line argument defaults
DEFAULT_STORE_BASE = os.path.join(
  RESULTS_BASE,
  "model_{0.now}_trim{0.trim}_r{0.repeats}_ep{0.epochs}")

VERBOSE_TRAIN = 2 # 0: none,  2: time, results,  1: 2 + batches progress
VERBOSE_EVAL = 2
SEEDS = [0, 1, 2]

OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore

DEBUG = True

def run(args) -> None:
  """Train and save models for all ignore area locations."""
  # pylint: disable=too-many-locals, too-many-statements

  def log_decorator(func):
    """Log accuracy and time to train model."""
    @wraps(func)
    def _wrapper(gen_fact, row: int, col: int, **kwargs) -> None:
      _timestart = time()
      func(gen_fact, row, col, **kwargs)
      # Log accuracies as exit
      assert softmax_model.metrics_names[1] == 'acc'
      assert softmax_model.metrics_names[2] == 'confidence'
      train_metrics = softmax_model.evaluate_generator(
        gen_fact.get_gen(gen_fact.slice_train, as_tuple=False),
        gen_fact.train_batches)
      val_metrics = softmax_model.evaluate_generator(
        gen_fact.get_gen(gen_fact.slice_valid, as_tuple=False),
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
    # Reinitialize model to new set of inital weight values
    cnn_logit.reset_weights()

    # Create data augmentation helper
    datagen = ImageDataGenerator(
      rotation_range=10,
      width_shift_range=0.1,
      height_shift_range=0.1,
      zoom_range=0.1,
    )
    print("\nAugmentation of training data:\n"
          "rotation_range: {0.rotation_range}\n"
          "width_shift_range: {0.width_shift_range}\n"
          "height_shift_range: {0.height_shift_range}\n"
          "brightness_range: {0.brightness_range}\n"
          "shear_range: {0.shear_range}\n"
          "zoom_range: {0.zoom_range}\n"
          "\n".format(datagen),
          flush=True)

    # Get data
    train_records = gen_fact.get_data(from_train=True)

    # Prep data augmentor
    datagen.fit(train_records.image)

    # Train model
    softmax_model.fit_generator(
      datagen.flow(train_records.image, train_records.trueLab,
                   batch_size=gen_fact.batch_size),
      gen_fact.train_batches,
      validation_data=gen_fact.get_gen(gen_fact.slice_valid),
      validation_steps=gen_fact.valid_batches,
      epochs=modelstore.epochs, verbose=VERBOSE_TRAIN,
      callbacks=[tensorboard] if all_pixels else None)

    # Save model
    modelstore.save_model(row=row, col=col, all_pixels=all_pixels)

  def do_one_experiment(rep: int) -> None:
    """Reset random, randomize dataset, train save all_pixel and sparse model.
    """
    # Start new model repetition
    with modelstore.create_repetition(rep):
      # Seed random number generator for this repetition
      random.seed(SEEDS[rep])
      np.random.seed(SEEDS[rep])

      # Get new randomized data generator
      gen_fact = dataset.new_gen_factory(rep)

      # Train and save all-pixel model
      print('\nModel with all pixels')
      sparse_ref.use_mask(False)
      train_once(gen_fact, 0, 0, all_pixels=True)

      # Train and save sparse model
      print('\nModel with random sparse areas')
      sparse_ref.use_mask(True)
      train_once(gen_fact, 0, 0)

  with ExitStack() as stack:
    # Create save base dir, cd to it, print date-time to console
    args.now = datetime.datetime.now().strftime(TIME_FORMAT)
    print(args.now)
    savedir = args.store_base.format(args)
    os.makedirs(savedir)
    os.chdir(savedir)

    # Add symlink to results
    if not args.no_symlink:
      link = os.path.join(RESULTS_BASE, model.DEFAULT_STORE_BASE)
      with suppress(FileNotFoundError):
        os.remove(link)
      os.symlink(os.getcwd(), link)

    # Start log file
    log = stack.enter_context(open('model_train_log.txt', 'w'))
    stack.enter_context(redirect_stdout(log)) # fix: never exit context

    # Set session for Keras
    sess = stack.enter_context(tf.Session())
    K.set_session(sess)

    # Get dataset generator factory, model store, and cnn
    dataset = data.get_store('.', args.dataset, trim=args.trim)
    modelstore = model.getmodelstore('.', dataset.name,
                                     args.repeats, args.obscure, args.epochs)

    # Model: Softmax training
    # corner -> sparsity -> obscured image + sparsity -> cnn_logit-> softmax

    # Input placeholders
    place_image = Input(shape=dataset.shape, name='image')

    # Program and CNN models
    _corner_ref, sparse_ref, cnn_logit, occluding_model, softmax_model = (
      make_prog_model(sess, modelstore,
                      dataset.shape, dataset.num_labels,
                      args.obscure,
                      place_image))
    softmax_model.compile(loss=keras.losses.sparse_categorical_crossentropy,
                          optimizer=OPTIMIZER, metrics=['accuracy', confidence])

    # Init tensorflow variables, plot model architecture
    #init = tf.variables_initializer(var_list=[obscure_layer.var_mask])
    #sess.run(init)
    plot_model(cnn_logit, to_file='model_plot_cnn.png', show_shapes=True)
    plot_model(occluding_model, to_file='model_plot_occlude.png',
               show_shapes=True)

    # # Use code below to see layer info in gtsrb_cnn
    # after calling model_soft.summary()
    # model_soft = Model(inputs=gtsrb_cnn.inputs,
    #                    outputs=Activation('softmax')(gtsrb_cnn.outputs[0]))
    # model_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
    #                    optimizer=OPTIMIZER, metrics=['accuracy', confidence])
    softmax_model.summary()

    # Do each experiment
    for rep in range(args.repeats):
      tensorboard = TensorBoard(log_dir="logs/{}".format(time())) # for callback
      do_one_experiment(rep)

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
    "700 fast, 6000 decent,  None full dataset. (default: %(default)s)",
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
