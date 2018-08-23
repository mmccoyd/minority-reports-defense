## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>,
##                          Neil Shah <neilshah430@berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Train model to classify prediction grid of mnist image as benign or attack.

For <repeats> different experiments:
  randomize the training data and save those randomized indexes,
  train and save models with <epochs> epochs.

Prediction grid is treated as an multi channel 'image'.

Optionally <trim> down the data set before starting.
By default, symlink results/models/models to the produced models.

Expects to run in ./code/src.

After creation,
 manually symlinked saved models you like from: ./results/models/models.

Log to file instead of console.

Example:
  ```
  # Real
  src$ python3 -m hinton_predict.main_trainmodels -repeats 3 -epochs 5

  # Debug
  src$ python3 -m hinton_predict. main_trainmodels -repeats 1 -epochs 1 \
                -trim 1000
  ```

Input:
  benign prediction grids in data_store
  attack prediction grids in attack store

Output:
  Trained models and parameters leading to them.
  ../../results/pred_YMD_HMS_args_foo
    models
"""

import argparse
import contextlib
from contextlib import ExitStack, redirect_stdout
import datetime
from functools import wraps
import os
from time import time
from typing import Tuple

import keras
from keras import backend as K
from keras.layers import Input, Activation
from keras.models import Model
import numpy as np
import tensorflow as tf

from config import TIME_FORMAT, RESULTS_BASE
import data
import model

# Command line argument defaults
DEFAULT_STORE_BASE = os.path.join(
  RESULTS_BASE,
  "pred_{0.now}_trim{0.trim}_r{0.repeats}_ep{0.epochs}")

VERBOSE_TRAIN = 2   # 0= nothing,  1: 2 + batches progress,  2: time, results
VERBOSE_EVAL = 2

OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore

def confidence(_y_true, y_pred):
  """Return confidence of top output label."""
  return tf.reduce_mean(tf.reduce_max(y_pred, axis=1), name='confidence')

def run(args) -> None:
  """Train and save model, for each repetition. Log summary statistics."""
  # pylint: disable=too-many-locals, too-many-statements

  def log_decorator(func):
    """Log accuracy and time to train model."""
    @wraps(func)
    def _wrapper(gen_fact, **kwargs) -> None:
      _timestart = time()
      func(gen_fact, **kwargs)
      # Log accuracies as exit
      assert model_soft.metrics_names[1] == 'acc'
      assert model_soft.metrics_names[2] == 'confidence'

      train_metrics = model_soft.evaluate_generator(
        gen_fact.get_gen(gen_fact.slice_train, as_tuple=False),
        gen_fact.train_batches)
      val_metrics = model_soft.evaluate_generator(
        gen_fact.get_gen(gen_fact.slice_valid, as_tuple=False),
        gen_fact.valid_batches)
      print(('Train acc: {t_a:7.5f}'
             'Validation acc: {v_a:7.5f}  con: {v_c:7.5f} '
             'Took {time:5.0f} seconds').format(
               t_a=train_metrics[1],
               v_a=val_metrics[1], v_c=val_metrics[2], time=time()-_timestart),
            flush=True)
    return _wrapper

  @log_decorator
  def train_once(gen_fact) -> None:
    """Train and save."""
    # Restore initial weights
    cnn_logit.restore_initialweights()

    # Train model
    model_soft.fit_generator(
      gen_fact.get_gen(gen_fact.slice_train), gen_fact.train_batches,
      validation_data=gen_fact.get_gen(gen_fact.slice_valid),
      validation_steps=gen_fact.valid_batches,
      epochs=modelstore.epochs, verbose=VERBOSE_TRAIN,)

    # Save model
    modelstore.save_model(0, 0, True) # hacked arguments

  def do_one_experiment(rep: int) -> Tuple[float, float, float]:
    """Randomize dataset, train and save full and obscured models."""
    # Start new model repetition
    with modelstore.create_repetition(rep):

      # Get new randomized data generator
      gen_fact = dataset.new_gen_factory(rep)

      # Train and save model
      train_once(gen_fact)

      # Get correct labels and validation data
      valid_id_label_data = gen_fact.get_data(gen_fact.slice_valid)
      valid_true_labels = np.empty(shape=(valid_id_label_data.shape[0],))
      valid_data = np.empty(shape=(valid_id_label_data.shape[0], 25, 25, 5))
      for val in range(valid_id_label_data.shape[0]):
        valid_true_labels[val] = valid_id_label_data[val][1]
        valid_data[val] = valid_id_label_data[val][2]

      # Get predicited labels
      predictions_both_labels = model_soft.predict(valid_data, verbose=0)
      argmax_array = np.argmax(predictions_both_labels, axis=1)
      predicted_labels = np.where(
        argmax_array == 0,
        np.zeros(shape=argmax_array.shape), np.ones(shape=argmax_array.shape))

      true_positive = sum([1 for i in range(len(predicted_labels))
                           if predicted_labels[i] == 1
                           and predicted_labels[i] == valid_true_labels[i]])
      precision = true_positive / sum(predicted_labels)
      recall = true_positive / sum(valid_true_labels)

      false_positive = sum([1 for i in range(len(predicted_labels))
                            if predicted_labels[i] == 1
                            and valid_true_labels[i] == 0]
                           )/(len(predicted_labels) - sum(predicted_labels))

      print("THE PRECISION IS: ", precision)
      print("THE RECALL IS: ", recall)
      print("The false positive rate IS:", false_positive)

      return (precision, recall, false_positive)

  with ExitStack() as stack:
    # Create save base dir, cd to it, print date-time to console
    args.now = datetime.datetime.now().strftime(TIME_FORMAT)
    print(args.now)
    savedir = args.store_base_pred_models.format(args)
    os.makedirs(savedir)
    os.chdir(savedir)

    log = stack.enter_context(open('main_model_train_log.txt', 'w'))
    stack.enter_context(redirect_stdout(log)) # fix: never exit context

    # Set session for Keras
    sess = stack.enter_context(tf.Session())
    K.set_session(sess)

    # Get dataset generator factory, model store, and cnn
    dataset = data.get_store(savedir, # where put random permutation
                             args.dataset, trim=args.trim)
    modelstore = model.getmodelstore(savedir, # where store model weights
                                     dataset.name,
                                     args.repeats, 0, # HACK 0 obscure
                                     args.epochs)
    cnn_logit = modelstore.getblankmodel()

    # Model: Softmax training
    # Image -> Obscure -> cnn_logit-> softmax
    place_img = Input(shape=dataset.shape, name='img')
    lay_logit = cnn_logit(place_img)
    model_soft = Model(inputs=place_img,
                       outputs=Activation('softmax')(lay_logit))
    model_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
                       optimizer=OPTIMIZER, metrics=['accuracy', confidence])

    # Init tensorflow variables
    init = tf.variables_initializer(var_list=[])
    sess.run(init)

    # Do each experiment
    stats = np.empty((args.repeats, 3), dtype=np.float32)
    for rep in range(args.repeats):
      stats[rep] = do_one_experiment(rep)

    # Print summary stats
    mean = np.mean(stats, axis=0) * 100
    std = np.std(stats, axis=0) * 100
    print(
      ('Precision mean: {:5.1f} std: {:5.1f}\n'
       'Recall    mean: {:5.1f} std: {:5.1f}\n'
       'False Pos mean: {:5.1f} std: {:5.1f}\n').format(
         mean[0], std[0],
         mean[1], std[1],
         mean[2], std[2],), flush=True)

    cnn_logit.cleanup()
    print('Done.')

def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(
    add_help=True, description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter)

  parser.add_argument(
    '-dataset', default='MNIST_PRED',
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
    '-store_base_pred_models', default=DEFAULT_STORE_BASE,
    help="Where to store prediction models. "
         "(default: %(default)s)",
  )

  args = parser.parse_args()
  run(args)
  print('Done trainmodels.')  # should go to console, regardless of logging.

if __name__ == '__main__':
  parse_args()
