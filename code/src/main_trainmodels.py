## main_trainmodels.py - Train models for all ignore areas with same train data
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>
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
By default, symlink results/models/models to the produced models.

Disk use:
  Each repeat takes about 2GB to save the models for all obscure areas.

Expects to run in ./code/src.

After creation,
 manually symlinked saved models you like from: ./results/models/models.

Usage:
  Real
  src$ python3 -m main_trainmodels -repeats 3 -epochs 30 -doall

  Testing for making full size predict grids
  src$ python3 -m main_trainmodels -trim 700 -repeats 2 -epochs 50 -doall

  Debug
  src$ python3 -m main_trainmodels -trim 700 -repeats 2 -epochs 4

Input:
  Labeled images data
  ../../data/datasets/mnist.npz

Output:
  Trained models and parameters leading to them.
  ../../results/models/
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
"""
import argparse
import configparser
import contextlib
from contextlib import ExitStack, redirect_stdout
import datetime
import os
from time import time

import keras
from keras import backend as K
from keras.layers import Input, Activation
from keras.models import Model
import tensorflow as tf

from config import TIME_FORMAT
from config import CNN_NAME
from config import DEFAULT_MODELSBASE, DEFAULT_MODELS_DIR, MODELS_REPS_DIR
from config import DATA_PERMUTE_FILE, MODEL_ALL_PIXELS, MODEL_OBSCURE
from AreaDropoutLayer import AreaDropOutLayer
from cnn import OurCNN
import data.mnist
from data.generator import GenFactory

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

def confidence(_y_true, y_pred):
  """Return confidence of top output label."""
  return tf.reduce_mean(tf.reduce_max(y_pred, axis=1), name='confidence')

def run(args) -> None:
  """Train and save models for all ignore area locations."""
  # pylint: disable=too-many-locals, too-many-statements

  def train_once(rep: int, x_pos: int, y_pos: int,
                 save_name: str = None) -> None:
    """Train and save for one obscure area."""
    _timestart = time()

    # Reload initial weights
    cnn_logit.load_weights('initial_weights_model.h5')

    # Set obscure window
    obscure_layer.set_corner((x_pos, y_pos))

    # Train model
    model_soft.fit_generator(
      gen_fact.train(), gen_fact.train_batches,
      validation_data=gen_fact.valid(),
      validation_steps=gen_fact.valid_batches,
      epochs=args.epochs, verbose=VERBOSE_TRAIN,)

    # Save model
    if save_name is None:
      save_name = MDL_FILE.format(rep=rep, row=x_pos, col=y_pos)
    cnn_logit.save_weights(save_name)

    # For debug, log accuracies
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

  def do_one_experiment(rep) -> None:
    """Pick dataset; train and save models."""
    # Make this experiment's models dir, start training log
    models_reps_dir = MODELS_REPS_DIR.format(rep=rep)
    os.makedirs(models_reps_dir, exist_ok=True)
    log = stack.enter_context(
      open(os.path.join(models_reps_dir, 'log_train.txt'), 'w'))
    stack.enter_context(redirect_stdout(log)) # fix: never exit context

    # Randomize data, save indices
    gen_fact.randomize()
    with open(PERMUTE_FILE.format(rep=rep), 'w') as perm_file:
      gen_fact.save_ratio_perm(perm_file)

    # Train and save model with no dropout window
    print('Model with all pixels')
    obscure_layer.set_size(0)
    train_once(
      rep, 0, 0, save_name=os.path.join(models_reps_dir, MODEL_ALL_PIXELS))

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

    log = stack.enter_context(open('log_train.txt', 'w'))
    stack.enter_context(redirect_stdout(log)) # fix: never exit context

    # Set session for Keras
    sess = stack.enter_context(tf.Session())
    K.set_session(sess)

    # Get data and generator
    (x_train, y_train), (_x_test, _y_test) = data.mnist.load_data(args.trim)
    gen_fact = GenFactory(x_train, y_train)
    im_sz = gen_fact.shape[0]
    im_c =  gen_fact.shape[2]

    # Start/End pixel values
    x_start, x_end = 10, 15 # have at least 3x3 voting area of ignore areas
    y_start, y_end = 10, 15
    if args.doall:
      x_start, x_end = 0, im_sz - args.obscure + 1
      y_start, y_end = 0, im_sz - args.obscure + 1
    print('x start, end, y start, end: {}, {}, {}, {}'.format(
      x_start, x_end, y_start, y_end))

    # Create CNN and save weights
    cnn_logit = OurCNN(im_sz, im_c, gen_fact.num_labels,
                       cnn_name=CNN_NAME, save=True)
    cnn_logit.save_weights('initial_weights_model.h5')

    # Create dropout layer
    obscure_layer = AreaDropOutLayer(sess, gen_fact.shape)

    # Model: Softmax training
    # Image -> AreaDrop -> cnn_logit-> softmax
    place_img = Input(shape=gen_fact.shape, name='img')
    lay_drop = obscure_layer(place_img)
    lay_logit = cnn_logit(lay_drop)
    model_soft = Model(inputs=place_img,
                       outputs=Activation('softmax')(lay_logit))
    model_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
                       optimizer=OPTIMIZER, metrics=['accuracy', confidence])

    # Init variables
    init = tf.variables_initializer(var_list=[obscure_layer.mask])
    sess.run(init)

    # Do each experiment
    for rep in range(args.repeats):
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
      link = os.path.join(os.pardir, DEFAULT_MODELS_DIR)
      with contextlib.suppress(FileNotFoundError):
        os.remove(link)
      os.symlink(os.getcwd(), link)

    print('Done.')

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
