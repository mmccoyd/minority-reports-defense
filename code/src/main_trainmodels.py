## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Train models for all ignore areas with same train data

For <repeats> different experiments:
  randomize the training data and save those randomized indexes,
  train and save models with <epochs> epochs.

Create models for:
  images with all pixels visible
  all possible locations of an <obscure> by <obscure> white out area

Log to file instead of console.

Optionally <trim> down the data set before starting.
By default, symlink results/models/models to the produced models.

Disk use:
  Each repeat takes about 2GB to save the models for all obscure areas.

Expects to run in ./code/src.

After creation,
 manually symlinked saved models you like from: ./results/<store_base>

# Examples
````
  Debug:
  src$ python3 -m main_trainmodels -dataset TINYMNIST -trim 700 -obscure 3

  Debug: Create small models to debug later phases
  src$ python3 -m main_trainmodels -dataset TINYMNIST -epochs 20 -obscure 3 \
               -store_base ../../results/my_foo_experiment_quick

  Real:
  src$ python3 -m main_trainmodels -repeats 3 -epochs 30 \
               -store_base ../../results/my_experiment_foo_bar

  Testing: for making full size predict grids (takes 25 minutes and 4 Gigs)
  src$ python3 -m main_trainmodels -trim 700 -repeats 2 -epochs 50
````

Input:
  Labeled images data
  ../../data/datasets/mnist.npz

Output:
  Trained models and parameters leading to them.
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

import tensorflow as tf
import keras
from keras import backend as K
from keras.layers import Input, Activation, Multiply
from keras.models import Model
from keras.callbacks import TensorBoard
from keras.utils import plot_model

from config import TIME_FORMAT, RESULTS_BASE
import data
import model
from layer.corner import CornerLayer
from layer.obscure import ObscureLayer
from layer.sparse import SparseLayer
from util_tensor import _d_print

# Command line argument defaults
DEFAULT_STORE_BASE = os.path.join(
  RESULTS_BASE,
  "model_{0.dataset}_{0.now}_trim{0.trim}_r{0.repeats}_ep{0.epochs}")

VERBOSE_TRAIN = 0 # 0: none,  2: time, results,  1: 2 + batches progress
VERBOSE_EVAL = 2

DEBUG = True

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
    def _wrapper(gen_fact, row: int, col: int, **kwargs) -> None:
      _timestart = time()
      func(gen_fact, row, col, **kwargs)
      # Log accuracies as exit
      assert model_soft.metrics_names[1] == 'acc'
      assert model_soft.metrics_names[2] == 'confidence'
      train_metrics = model_soft.evaluate_generator(
        gen_fact.get_gen(gen_fact.slice_train, as_tuple=False),
        gen_fact.train_batches)
      val_metrics = model_soft.evaluate_generator(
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
    # Set obscure location and restore initial weights
    obscure_layer.set_mask_corner((row, col))
    cnn_logit.restore_initialweights()

    # Train model
    model_soft.fit_generator(
      gen_fact.get_gen(gen_fact.slice_train), gen_fact.train_batches,
      validation_data=gen_fact.get_gen(gen_fact.slice_valid),
      validation_steps=gen_fact.valid_batches,
      epochs=modelstore.epochs, verbose=VERBOSE_TRAIN,
      callbacks=[tensorboard] if all_pixels else None)

    # Save model
    modelstore.save_model(row=row, col=col, all_pixels=all_pixels)

  def do_one_experiment(rep: int) -> None:
    """Randomize dataset, train and save full and obscured models."""
    # Start new model repetition
    with modelstore.create_repetition(rep):

      # Get new randomized data generator
      gen_fact = dataset.new_gen_factory(rep)

      # Train and save all-pixel model
      print('Model with all pixels')
      obscure_layer.set_mask_size(0)
      train_once(gen_fact, 0, 0, all_pixels=True)

      return

      # Train and save at each obscure location
      print('Models with obscure areas')
      obscure_layer.set_mask_size(modelstore.obscure)
      for row in range(0, dataset.shape[0] - modelstore.obscure + 1,
                       model.ROW_SKIP):
        for col in range(0, dataset.shape[0] - modelstore.obscure + 1,
                         model.COL_SKIP):
          train_once(gen_fact, row, col)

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
      with contextlib.suppress(FileNotFoundError):
        os.remove(link)
      os.symlink(os.getcwd(), link)

    log = stack.enter_context(open('model_train_log.txt', 'w'))
    stack.enter_context(redirect_stdout(log)) # fix: never exit context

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
    # Image -> Obscure -> cnn_logit-> softmax

    # Place holders
    place_image = Input(shape=dataset.shape, name='image')
    place_dummy = Input(shape=(1,), dtype=tf.bool, name='dummy')
    _d_print(place_image, 'place_image')
    _d_print(place_dummy, 'place_dummy')

    # Create random corners and sparsity mask
    range_size = dataset.shape[0] - args.obscure + 1
    lay_corner = CornerLayer(range_size)(place_dummy)
    lay_sparse = SparseLayer(dataset.shape, args.obscure)(lay_corner)
    _d_print(lay_sparse, 'lay_sparse')

    # Obscure image based on sparsity mask
    obscured_image = Multiply(name='obscured_image')([place_image, lay_sparse])
    _d_print(obscured_image, 'obscured_image')

    # CNN model
    lay_logit = cnn_logit(
      _d_print([obscured_image, lay_sparse], 'cnn_logit call input')
    )
    _d_print(lay_logit, 'cnn_logit out')
    tf.summary.histogram("lay_logit", lay_logit) # add logit to tensorboard

    # Program model
    model_soft = Model(inputs=[place_image, place_dummy],
                       outputs=Activation('softmax', name='softmax')(lay_logit))
    model_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
                       optimizer=OPTIMIZER, metrics=['accuracy', confidence])

    # Init tensorflow variables, plot model architectures
    init = tf.variables_initializer(var_list=[obscure_layer.var_mask])
    sess.run(init)
    plot_model(cnn_logit, to_file='model_plot_cnn.png', show_shapes=True)
    plot_model(model_soft, to_file='model_plot_obscure.png', show_shapes=True)

    # This is ineffective and needs work
    merged = tf.summary.merge_all()
    writer = tf.summary.FileWriter('.', sess.graph, session=sess) # events.out
    #writer.add_event(merged)

    # Do each experiment
    for rep in range(args.repeats):
      #mycall = MyCall(log_dir="logs/{}".format(rep),
      #                image=place_image,
      #                corner=place_corner,
      #                obs_image=obscured_image)
      tensorboard = TensorBoard(log_dir="logs/{}".format(time())) # for callback
      do_one_experiment(rep)

    cnn_logit.cleanup()
    print('Done.')

def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(
    add_help=True, description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter)

  parser.add_argument(
    '-dataset', default=data.DEFAULT_DATASET,
    help="What dataset to use. (default: %(default)s)",
  )
  parser.add_argument(
    '-trim', type=int, default=model.DEFAULT_TRIM,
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
    '-obscure', type=int, default=model.DEFAULT_OBSCURE,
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
  run(args)
  print('Done trainmodels.')  # should go to console, regardless of logging.

if __name__ == '__main__':
  parse_args()
