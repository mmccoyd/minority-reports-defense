## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Train models for all ignore areas with same train data

For <repeats> different experiments:
  randomize the training data and save those randomized indexes,
  train and save models with <epochs> epochs.

Create models for:
  the full input images,
  all possible locations of an <obscure> by <obscure> white out area.

Log to file instead of console.

Optionally <trim> down the data set before starting.
By default, symlink results/models/models to the produced models.

Disk use:
  Each repeat takes about 2GB to save the models for all obscure areas.

Expects to run in ./code/src.

After creation,
 manually symlinked saved models you like from: ./results/models/models.

Usage:
  Real
  src$ python3 -m main_trainmodels -repeats 3 -epochs 30

  Testing for making full size predict grids
  src$ python3 -m main_trainmodels -trim 700 -repeats 2 -epochs 50

  Debug model
  src$ python3 -m main_trainmodels -dataset TINYMNIST -trim 700 -obscure 3

  Create small models to debug later phases
  src$ python3 -m main_trainmodels -dataset TINYMNIST -epochs 20 -obscure 3

Input:
  Labeled images data
  ../../data/datasets/mnist.npz

Output:
  Trained models and parameters leading to them.
  ../../results/models/
    models: symlink to next item
    models<timestamp>_<parameters>/
"""

import argparse
import contextlib
from contextlib import ExitStack, redirect_stdout
import datetime
from functools import wraps
import os
from time import time

import keras
from keras import backend as K
from keras.layers import Input, Activation
from keras.models import Model
import tensorflow as tf

from config import TIME_FORMAT
from config import DEFAULT_DATASET
from config import DEFAULT_MODELSBASE, DEFAULT_MODELS_DIR
from AreaDropoutLayer import AreaDropOutLayer
import data
import model

# Command line argument defaults
DEFAULT_TRIM = None
DEFAULT_REPEATS = 1
DEFAULT_EPOCHS = 1
DEFAULT_OBSCURE = 8
DEFAULT_SAVEBASE = os.path.join(
  DEFAULT_MODELSBASE,
  "{0.dataset}_{0.now}_trim{0.trim}_r{0.repeats}_ep{0.epochs}")

VERBOSE_TRAIN = 0   # 0= nothing,  1: 2 + batches progress,  2: time, results
VERBOSE_EVAL = 2

# How many pixels are skipped per iteration
ROW_SKIP = 1
COL_SKIP = 1

OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore


def confidence(_y_true, y_pred):
  """Return confidence of top output label."""
  return tf.reduce_mean(tf.reduce_max(y_pred, axis=1), name='confidence')

def run(args) -> None:
  """Train and save models for all ignore area locations."""
  # pylint: disable=too-many-locals, too-many-statements

  def log_decorator(func):
    """Log accuracy and time to train model."""
    @wraps(func)
    def _wrapper(gen_fact, x_pos, y_pos, **kwargs) -> None:
      _timestart = time()
      func(gen_fact, x_pos, y_pos, **kwargs)
      # Log accuracies as exit
      assert model_soft.metrics_names[1] == 'acc'
      assert model_soft.metrics_names[2] == 'confidence'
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
    return _wrapper

  @log_decorator
  def train_once(gen_fact, row: int, col: int,
                 all_pixels: bool = False) -> None:
    """Train and save for one obscure area."""
    # Set obscure location and restore initial weights
    obscure_layer.set_corner((row, col))
    cnn_logit.restore_initialweights()

    # Train model
    model_soft.fit_generator(
      gen_fact.train(), gen_fact.train_batches,
      validation_data=gen_fact.valid(),
      validation_steps=gen_fact.valid_batches,
      epochs=modelstore.epochs, verbose=VERBOSE_TRAIN,)

    # Save model
    modelstore.save_model(row=row, col=col, all_pixels=all_pixels)

  def do_one_experiment(rep: int) -> None:
    """Randomize dataset, train and save full and obscured models."""
    # Start new model repetition,  start training log
    models_reps_dir = modelstore.create_repetition(rep)
    log = stack.enter_context(
      open(os.path.join(models_reps_dir, 'train_log.txt'), 'w'))
    stack.enter_context(redirect_stdout(log)) # fix: never exit context

    # Get new randomized data generator
    gen_fact = dataset.new_gen_factory(rep)

    # Train and save model with no dropout window
    print('Model with all pixels')
    obscure_layer.set_size(0)
    train_once(gen_fact, 0, 0, all_pixels=True)

    # Set obscure area to a real size
    obscure_layer.set_size(modelstore.obscure)

    # Train and save at each obscure location
    print('Models with obscure areas')
    for row in range(0, dataset.shape[0] - modelstore.obscure + 1, ROW_SKIP):
      for col in range(0, dataset.shape[0] - modelstore.obscure + 1, COL_SKIP):
        train_once(gen_fact, row, col)

  with ExitStack() as stack:
    # Create save base dir, cd to it, print date-time to console
    args.now = datetime.datetime.now().strftime(TIME_FORMAT)
    print(args.now)
    savedir = args.savebase.format(args)
    os.makedirs(savedir)
    os.chdir(savedir)

    log = stack.enter_context(open('train_log.txt', 'w'))
    stack.enter_context(redirect_stdout(log)) # fix: never exit context

    # Set session for Keras
    sess = stack.enter_context(tf.Session())
    K.set_session(sess)

    # Get dataset generator factory
    dataset = data.factory(args.dataset, '.', trim=args.trim)

    # Create model store
    modelstore = model.getmodelstore('.', dataset.name,
                                     args.obscure, args.repeats, args.epochs)

    # Create CNN and save weights
    cnn_logit = modelstore.getnewmodel()

    # Create obscure layer
    obscure_layer = AreaDropOutLayer(sess, dataset.shape)

    # Model: Softmax training
    # Image -> AreaDrop -> cnn_logit-> softmax
    place_img = Input(shape=dataset.shape, name='img')
    lay_drop = obscure_layer(place_img)
    lay_logit = cnn_logit(lay_drop)
    model_soft = Model(inputs=place_img,
                       outputs=Activation('softmax')(lay_logit))
    model_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
                       optimizer=OPTIMIZER, metrics=['accuracy', confidence])

    # Init tensorflow variables
    init = tf.variables_initializer(var_list=[obscure_layer.mask])
    sess.run(init)

    # Do each experiment
    for rep in range(args.repeats):
      do_one_experiment(rep)

    # Add symlink to results
    if not args.no_symlink:
      link = os.path.join(os.pardir, DEFAULT_MODELS_DIR)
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

  parser.add_argument(
    '-dataset', default=DEFAULT_DATASET,
    help="What dataset to use. (default: %(default)s)",
  )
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
    help="Where to save experiment (models and datasets). "
         "(default: %(default)s)",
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
