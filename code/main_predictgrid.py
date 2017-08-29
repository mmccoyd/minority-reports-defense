## DropoutMetrics.py - Get grid of ignore area CNN prediction for validation set
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>,
##                     Won Park <wonpark@berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Make predictions for validation set for each location of ignore area.

Repeats the full ensemble a few times,
  randomizing data,
  writing true labels to file,
  For each location of ignore area, writing a line of predictions to file.

"""

import argparse
from contextlib import ExitStack, redirect_stdout
import json
from time import localtime, strftime, time

import keras
from keras.layers import Input, Activation, Lambda
from keras.models import Model
from keras import backend as K
import numpy as np
import tensorflow as tf

from AreaDropoutLayer import AreaDropOutLayer
from cnn import OurCNN
from data import IM_SZ, IM_C, INPUT_SHAPE, NUM_LABELS
import data.mnist
from data.generator import GenFactory

MODEL_NAME = 'LeNet'  # Model BN is not suited for small training sets.

OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore
VERBOSE_TRAIN = 0   # 0= nothing,  1: 2 + batches progress,  2: time, results
VERBOSE_EVAL = 2

# How many pixels are skipped per iteration
XSKIP = 1
YSKIP = 1

# Command line argument defaults
DEFAULT_EPOCHS = 1
DEFAULT_REPEATS = 3
DEFAULT_TRIM = None
DEFAULT_LOG = False
DEFAULT_SIZE = 8
DEFAULT_TESTING = False

def confidence(_y_true, y_pred):
  """Return confidence of top output label."""
  return tf.reduce_mean(tf.reduce_max(y_pred, axis=1), name='confidence')

def run(args):
  """Train and get predictions for all ignore locations."""
  # pylint: disable=too-many-locals, too-many-statements

  def train_pred_once(x_pos: int, y_pos: int):
    """Train for one ignore area and get predictions for all of validation."""
    _timestart = time()

    # Print what pixel we are on
    print('({:2d},{:2d}): '.format(x_pos, y_pos), end=' ')

    # Reload initial weights
    cnn_logit.load_weights('initial_weights_model.h5')

    # Set appropriate dropout window
    dropout_layer.setCorner((x_pos, y_pos))

    # Train
    model_soft.fit_generator(
      gen_fact.train(), gen_fact.train_batches,
      validation_data=gen_fact.valid(),
      validation_steps=gen_fact.valid_batches,
      epochs=args.epochs, verbose=VERBOSE_TRAIN,)

    # Report train accuracy (lost if not capture now)
    my_gen, batches = (gen_fact.train(as_tuple=False),
                       gen_fact.train_batches)
    _metrics = model_soft.evaluate_generator(my_gen, batches)
    assert model_soft.metrics_names[1] == 'acc'
    print('train acc: {:7.5f}'.format(_metrics[1]), end=', ')

    # Report validation accuracy (helpful for debugging)
    my_gen, batches = (gen_fact.valid(as_tuple=False),
                       gen_fact.valid_batches)
    _metrics = model_soft.evaluate_generator(my_gen, batches)
    assert model_soft.metrics_names[1] == 'acc'
    print('valid acc: {:7.5f}'.format(_metrics[1]), end=', ')

    # Get validation predictions
    my_gen, batches = (gen_fact.valid(as_tuple=True),
                       gen_fact.valid_batches)
    preds = model_int.predict_generator(my_gen, batches)

    print("Took {:5.0f} seconds".format(time()-_timestart), end='')
    print()
    return preds

  now = strftime("%Y_%m_%d_%a_%H%M%S_%Z", localtime())
  print(now)

  with ExitStack() as stack:
    if args.log:
      log = stack.enter_context(open('../results/' + now + '.txt', 'w'))
      stack.enter_context(redirect_stdout(log))

    # Start/End pixel values
    x_start, x_end = 0, IM_SZ - args.size + 1
    y_start, y_end = 0, IM_SZ - args.size + 1
    if args.testing:
      x_start, x_end = 10, 15 # so have at least 3x3 voting area of ignore areas
      y_start, y_end = 10, 15
    print('x start, end, y start, end: {}, {}, {}, {}'.format(
      x_start, x_end, y_start, y_end))

    # Get data and generator factory
    (x_train, y_train), (_x_test, _y_test) = data.mnist.load_data(args.trim)
    gen_fact = GenFactory(x_train, y_train)

    # Create Model and save weights
    cnn_logit = OurCNN(IM_SZ, IM_C, NUM_LABELS, cnn_name=MODEL_NAME)
    cnn_logit.save_weights('initial_weights_model.h5')

    # Record parameters
    print('Epochs: {0.epochs}, Repeats: {0.repeats}, Window: {0.size}'
          .format(args))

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

    # Model: Int prediction
    # Image -> AreaDrop -> cnn_logit-> argmax
    arg_max = Lambda(K.argmax)
    model_int = Model(inputs=place_img, outputs=arg_max(lay_logit))

    for rep in range(args.repeats):
      print('repeat {}'.format(rep))

      # Randomize data
      gen_fact.randomize()

      # Print correct labels
      print('True labels:')
      gen = gen_fact.valid()
      labels = []
      for _batch in range(0, gen_fact.valid_batches):
        labels.extend(next(gen)[1].tolist())
      print(json.dumps(labels))

      # Print predictions with no dropout window
      print('Predicted full net:')
      dropout_layer.setSize(0)
      full_pred = train_pred_once(0, 0)
      print(json.dumps(full_pred.tolist()))

      # Set sticker ignore area
      dropout_layer.setSize(args.size)

      # Array for predictions
      preds_grid = np.zeros(
        (IM_SZ, IM_SZ, gen_fact.valid_batches * gen_fact.batch_size), np.int8)

      # Train and predict at each ignore location
      for x_pos in range(x_start, x_end, XSKIP):
        for y_pos in range(y_start, y_end, YSKIP):
          preds_grid[x_pos, y_pos, :] = train_pred_once(x_pos, y_pos)

      # Print predictions
      print('Predicted grid:')
      print(json.dumps(preds_grid[x_start:x_end, y_start:y_end, :].tolist()))

    print('Done\n')

def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(add_help=True, description=__doc__)

  parser.add_argument(
    '-epochs', metavar='epochs', dest='epochs', type=int,
    default=DEFAULT_EPOCHS,  # 10 works, 20 good, 30-40 max for MNIST
    help="Number of training steps.",
  )
  parser.add_argument(
    '-repeats', metavar='repeats', dest='repeats', type=int,
    default=DEFAULT_REPEATS,  # 3 at min, 5 is good, 10 is sufficient
    help="Number of repetitions of experiments to find median.",
  )
  parser.add_argument(
    '-trim', metavar='trim', dest='trim', type=int,
    default=DEFAULT_TRIM,  # 700 fast, 6000 decent,  None full data
    help="When to stop reading data for train/val sets.",
  )
  parser.add_argument(
    '-log', metavar='log', dest='log', type=bool,
    default=DEFAULT_LOG,
    help="Whether prints should go to log file.",
  )
  parser.add_argument(
    '-size', metavar='size', dest='size', type=int,
    default=DEFAULT_SIZE,
    help="Size of window.",
  )
  parser.add_argument(
    '-testing', metavar='testing', dest='testing', type=bool,
    default=DEFAULT_TESTING,
    help="Whether to just do a few pixels.",
  )

  args = parser.parse_args()
  run(args)
  print('Done') # which should go to console, regardless of logging.

if __name__ == '__main__':
  parse_args()
