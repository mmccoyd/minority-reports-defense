## main_trainmodels.py - Train models for all ignore areas with same train data
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
For <repeats> different experiments,
train and save models with <epochs> epochs,
after randomizing the training data
and saving that experiment's train/validation split and indexes.
Create models for both the full input images
and separate models for all possible locations of an <obscure> by <obscure>
area of the training data whited out.
Log to file instead of console.

Optionally <trim> down the data set before starting.
By default, <doall> is false, so only do for a few ignore areas for testing.
Each repeat takes about 2GB on disk to save the models for all obscure areas.

Expects to run in ./code/.
Results go up and over in ./results/models/models<timestamp>/models<repeat>.
After creation,
 manually symlinked saved models you like from: ./results/models/models.

Usage:
  Real
  python3 -m main_trainmodels -repeats 3 -epochs 20 -doall

  Testing for making full size predict grids
  python3 -m main_trainmodels -trim 700 -repeats 2 -epochs 50 -doall

  Debug
  python3 -m main_trainmodels -trim 700 -repeats 2 -epochs 4
"""
import argparse
import configparser
from contextlib import ExitStack, redirect_stdout
import datetime
import os
from time import time

import keras
from keras.layers import Input, Activation
from keras.models import Model
import tensorflow as tf

from AreaDropoutLayer import AreaDropOutLayer
from cnn import OurCNN
from data import IM_SZ, IM_C, INPUT_SHAPE, NUM_LABELS
import data.mnist
from data.generator import GenFactory

# Command line argument defaults
DEFAULT_TRIM = None
DEFAULT_REPEATS = 1
DEFAULT_EPOCHS = 1
DEFAULT_OBSCURE = 8
DEFAULT_SAVEBASE = ("../results/models/models_"
                    "{0.now}_trim{0.trim}_r{0.repeats}_ep{0.epochs}{all:}")

CNN_NAME = 'LeNet'  # Model BN is not suited for small training sets.

OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore
VERBOSE_TRAIN = 0   # 0= nothing,  1: 2 + batches progress,  2: time, results
VERBOSE_EVAL = 2

# How many pixels are skipped per iteration
XSKIP = 1
YSKIP = 1

TIME_FORMAT = "%Y%m%d_%H%M%S"  # YYYYMMDD_HHMMSS
# Results of each repeat
REPEAT_DIR = './models{rep}/'
PERM_FILE = REPEAT_DIR + "data_perm"      # TODO likely should be in data.?
MDL_FILE = REPEAT_DIR + "model_ig_tl_{row}_{col}" # tl = top left

def confidence(_y_true, y_pred):
  """Return confidence of top output label."""
  return tf.reduce_mean(tf.reduce_max(y_pred, axis=1), name='confidence')

def run(args) -> None:
  """Train and save models for all ignore area locations."""

  def train_once(rep: int, x_pos: int, y_pos: int,
                 save_name: str = None) -> None:
    """Train and save for one obscure area."""
    _timestart = time()

    # Reload initial weights
    cnn_logit.load_weights('initial_weights_model.h5')

    # Set obscure window
    dropout_layer.setCorner((x_pos, y_pos))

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
             v_a=val_metrics[1], v_c=val_metrics[2], time=time()-_timestart))

  def do_one_experiment(rep) -> None:
    """Pick dataset; train and save models."""
    # Make this experiment's models dir, start training log
    os.makedirs(REPEAT_DIR.format(rep=rep), exist_ok=True)
    log = stack.enter_context(
      open((REPEAT_DIR + 'log_train.txt').format(rep=rep), 'w'))
    stack.enter_context(redirect_stdout(log)) # fix: never exit context

    # Randomize data, save indices
    gen_fact.randomize()
    with open(PERM_FILE.format(rep=rep), 'w') as perm_file:
      gen_fact.save_ratio_perm(perm_file)

    # Train and save model with no dropout window
    print('Model with all pixels')
    dropout_layer.setSize(0)
    train_once(
      rep, 0, 0, save_name=(REPEAT_DIR + "/model_all_pixels").format(rep=rep))

    # Set sticker ignore area
    dropout_layer.setSize(args.obscure)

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

    # Start/End pixel values
    x_start, x_end = 10, 15 # have at least 3x3 voting area of ignore areas
    y_start, y_end = 10, 15
    if args.doall:
      x_start, x_end = 0, IM_SZ - args.obscure + 1
      y_start, y_end = 0, IM_SZ - args.obscure + 1
    print('x start, end, y start, end: {}, {}, {}, {}'.format(
      x_start, x_end, y_start, y_end))

    # Estimate space needs, ensure have, else halt

    # Get data and generator
    (x_train, y_train), (_x_test, _y_test) = data.mnist.load_data(args.trim)
    gen_fact = GenFactory(x_train, y_train)

    # Create CNN and save weights
    cnn_logit = OurCNN(IM_SZ, IM_C, NUM_LABELS, cnn_name=CNN_NAME,
                       save=True)
    cnn_logit.save_weights('initial_weights_model.h5')

    # Record parameters
    print('Epochs: {0.epochs}, Window: {0.obscure}'.format(args))

    # Create dropout layer
    dropout_layer = AreaDropOutLayer()

    # Model: Softmax training
    # Image -> AreaDrop -> cnn_logit-> softmax
    place_img = Input(shape=INPUT_SHAPE, name='img')
    lay_drop = dropout_layer(place_img)
    lay_logit = cnn_logit(lay_drop)
    model_soft = Model(inputs=place_img,
                       outputs=Activation('softmax')(lay_logit))
    model_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
                       optimizer=OPTIMIZER, metrics=['accuracy', confidence])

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

def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(
    add_help=True, description=__doc__,
    formatter_class=argparse.ArgumentDefaultsHelpFormatter)

  parser.add_argument(
    '-trim', type=int, default=DEFAULT_TRIM,
    help="When to stop reading data for train/val sets. "
    "700 fast, 6000 decent,  None full data",
  )
  parser.add_argument(
    '-repeats', type=int, default=DEFAULT_REPEATS,
    help="Number of repetitions of experiments to find median. "
    "3 at minimum for good science, 5 is good, 10 is sufficient",
  )
  parser.add_argument(
    '-epochs', type=int, default=DEFAULT_EPOCHS,
    help="Number of training steps. "
    "10 works, 20 good, 30-40 max for MNIST",
  )
  parser.add_argument(
    '-obscure', type=int, default=DEFAULT_OBSCURE,
    help="Size of obscure window. 6x6 sticker seems fun, so 8 obscure.",
  )
  parser.add_argument(
    '-savebase', default=DEFAULT_SAVEBASE,
    help="Where to save models.",
  )
  parser.add_argument(
    '-doall', action='store_true',
    help="Predict for all obscure locations or just test code with a few.",
  )

  args = parser.parse_args()
  run(args)
  print('Done') # which should go to console, regardless of logging.

if __name__ == '__main__':
  parse_args()
