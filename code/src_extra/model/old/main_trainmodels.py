## Copyright (C) 2017, 2018, 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.


OLD OLD OLD

Moved to model.main_train
  less a bit of the random setting and logging to tensorboard.

"""
Train two models: all-pixel and sparse.

For <repeats> different experiments:
  randomize the training data and save those randomized indexes,
  train and save models with <epochs> epochs.

Create models for:
  images with all pixels visible
  random <occlude> sided square grayed out

Log to file instead of console.

Optionally <trim> down the data set before starting.
By default, symlink results/models/models to the produced models.

Expects to run in ./code/src.

After creation,
 manually symlinked saved models you like from.

Config read from config.cfg:
  dataset, occlude, epochs, repeats, ...

# Usage
```
  src$ python3 -m main_trainmodels
```

Input:
  Labeled images data in a store accessed through data api.
  ../../data/foo

Output:
  Trained models and parameters leading to them.
  ../results/...
    models: symlink to next item
    models<timestamp>_<parameters>/
"""

from contextlib import ExitStack, redirect_stdout, suppress
import os
import random

import tensorflow as tf
tf.set_random_seed(0)
import tensorflow.keras
from tensorflow.keras import backend as K
from tensorflow.keras.callbacks import TensorBoard
from tensorflow.keras.layers import Input

import numpy as np  # to set seed

from config import cfg

from lib.callbacks.accuracy import Accuracy
import data
import model
from model.make_prog import make_prog_model
from model.util import confidence  # as logging metric in training
from lib.util.tensor import _d_print

VERBOSE_TRAIN = 2 # 0: none,  2: time, results,  1: 2 + batches progress

DEBUG = True

def run(cfg) -> None:
  """Train and save models for all ignore area locations."""
  # pylint: disable=too-many-locals, too-many-statements

  def train_once(occlude: bool = True) -> None:
    """Train and save one model."""

    # Datasets and Iterators
    dataset_train = gen_fact.get_dataset(
      gen_fact.slice_train, cfg.occlude if occlude else None).repeat()
    iter_train = dataset_train.make_initializable_iterator()
    sess.run(iter_train.initializer)

    dataset_valid = gen_fact.get_dataset(
      gen_fact.slice_valid).repeat()
    iter_valid = dataset_valid.make_initializable_iterator()
    sess.run(iter_valid.initializer)

    # Train model
    history = softmax_model.fit(
      iter_train,
      steps_per_epoch=gen_fact.train_batches,
      epochs=modelstore.epochs,

      validation_data=iter_valid,
      validation_steps=gen_fact.valid_batches,

      verbose=VERBOSE_TRAIN,
      callbacks=[Accuracy(gen_fact)]# + ([tensorboard] if all_pixels else [])
    )

    # Save model and accuracy
    modelstore.save_model(history, all_pixels=(not occlude))

  def prep():
    """Create, complile, graph and return models."""
    # Session prep
    sess = tf.Session()
    K.set_session(sess)

    # Make models, compile
    cnn_logit, softmax_model = (
      make_prog_model(modelstore,
                      place_image, place_sparse))
    softmax_model.compile(
      optimizer=tensorflow.keras.optimizers.Adadelta(),
      loss=tensorflow.keras.losses.sparse_categorical_crossentropy,
      metrics=['accuracy', confidence])

    # Init tensorflow variables, plot model architecture
    #init = tf.variables_initializer(var_list=[occlude_layer.var_mask])
    #sess.run(init)

    # Debug: Plot models, as graphic and text
    modelstore.plot_model(cnn_logit, 'model{rep}_plot_cnn.png'.format(rep=rep))
    softmax_model.summary()

    return (sess, cnn_logit, softmax_model)

  with ExitStack() as stack:
    # Create new model dir under store base
    os.mkdir(cfg.model_savedir_new)

    # Start log file
    log = stack.enter_context(open(os.path.join(cfg.model_savedir_new,
                                                'model_train_log.txt'), 'w'))
    stack.enter_context(redirect_stdout(log)) # fix: never exit context

    # Get dataset, as image source
    dataset = data.restore_store(cfg.data_savedir_lnk) # initally for shape

    # Get model store to store models
    modelstore = model.getmodelstore(cfg.model_savedir_new, dataset.name,
                                     cfg.reps, cfg.occlude, cfg.epochs)
    # Add model store link
    if cfg.model_symlink_create:
      link = os.path.join(cfg.results_base, cfg.model_base)
      with suppress(FileNotFoundError):
        os.remove(link)
      os.symlink(cfg.model_subdir, link)

    for rep in range(cfg.reps):

      #tensorboard = TensorBoard(
      #  log_dir=os.path.join(cfg.model_savedir_new,
      #                       "logs/{}".format(time()))) #callback

      # Input placeholders
      place_image = Input(shape=dataset.shape, name='image')
      place_sparse = Input(shape=dataset.shape[:2] + (1,), name='sparse')

      with modelstore.create_repetition(rep):

        # Seed random number generator for this repetition
        random.seed(cfg.data_seeds[rep])
        np.random.seed(cfg.data_seeds[rep])

        # Get image source as new randomized data generator
        gen_fact = dataset.get_gen_factory(rep)

        # Train and save all-pixel model
        #print('\nModel trained with all pixels')
        #(sess, cnn_logit, softmax_model) = prep()
        #train_once(occlude = False)
        #sess.close()

        # Train and save occlude model
        print('\nModel trained with random occlude areas')
        (sess, cnn_logit, softmax_model) = prep()
        train_once(occlude = True)
        sess.close()

    print('Done.')


if __name__ == '__main__':
  # Run with loaded cfg
  run(cfg)
  print('Done train models.')
