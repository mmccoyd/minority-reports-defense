## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>,
##                     Xinyu Liu <xinyuliu@berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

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

Disk use:

Expects to run in ./code/src.

After creation,
 manually symlinked saved models you like from: ./results/gtsrb_models/models.

Config read from config.cfg:
  epochs, occlude, ...

# Usage
````
  src$ python3 -m main_trainmodels_gtsrb
````

Input:
  Labeled images data
  ../data/GTSRB/Processed_Final_Training/images/

Output:
  Trained models and parameters leading to them.
  ../results/...
    models: symlink to next item
    models<timestamp>_<parameters>/
      log_train.txt:  with general data
      cnn.config:  shape of data
      train.config:  occlude, repeat, epochs
      models<repeat>/
        data_perm:  train/validation ratio and image id permutations
        log_train.txt:  accuracy and confidence values
        model_all_pixels:  model trained on full image
        model_if_tl_x_y:  models trained on occluded images

Train and save a CNN model on GTSRB dataset.
"""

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
from keras.layers import Input
from keras.preprocessing.image import ImageDataGenerator
import numpy as np  # to set seed

try: # import plot_model if not on server
  import pydot
  from keras.utils import plot_model
except ImportError: # otherwise define as no-op
  def plot_model(*args, **kwargs):
    pass

from config import cfg

import data
import model
from model.make_prog import make_prog_model
from model.util import confidence  # as logging metric in training
from util.tensor import _d_print


VERBOSE_TRAIN = 2 # 0: none,  2: time, results,  1: 2 + batches progress
VERBOSE_EVAL = 2

DEBUG = True

def print_data_augs(name: str, data_aug: ImageDataGenerator) -> None:
  """Print settings in ImageDataGenerator"""
  print("\nAugmentation of {} data:\n".format(name))
  print("featurewise_center: {0.featurewise_center}\n"
        "featurewise_std_normalization: {0.featurewise_std_normalization}\n"
        "zca_whitening: {0.zca_whitening}\n"
        "rotation_range: {0.rotation_range}\n"
        "width_shift_range: {0.width_shift_range}\n"
        "height_shift_range: {0.height_shift_range}\n"
        "zoom_range: {0.zoom_range}\n"
        "horizontal_flip: {0.horizontal_flip}\n"
        "\n".format(data_aug),
        flush=True)

def run(cfg) -> None:
  """Train and save models for all ignore area locations."""
  # pylint: disable=too-many-locals, too-many-statements

  datagen_train = None
  datagen_valid = None

  def log_decorator(func):
    """Log accuracy and time to train model."""
    @wraps(func)
    def _wrapper(gen_fact, **kwargs) -> None:
      _timestart = time()
      func(gen_fact, **kwargs)
      # Log accuracies as exit
      assert softmax_model.metrics_names[1] == 'acc'
      assert softmax_model.metrics_names[2] == 'confidence'
      train_metrics = softmax_model.evaluate_generator(
        gen_fact.get_gen(gen_fact.slice_train, as_tuple=False),
        gen_fact.train_batches)
      val_metrics = softmax_model.evaluate_generator(
        gen_fact.get_gen(gen_fact.slice_valid, as_tuple=False),
        gen_fact.valid_batches)
      print(('Train acc: {t_a:7.5f} '
             'Validation acc: {v_a:7.5f}  con: {v_c:7.5f} '
             'Took {time:5.0f} seconds').format(
               t_a=train_metrics[1],
               v_a=val_metrics[1], v_c=val_metrics[2], time=time()-_timestart),
            flush=True)
    return _wrapper

  @log_decorator
  def train_once(gen_fact, all_pixels: bool = False) -> None:
    """Train and save one model."""
    # Reinitialize model to new set of inital weight values
    cnn_logit.reset_weights()

    # Augment Training data
    datagen_train = ImageDataGenerator(
      featurewise_center=False,
      featurewise_std_normalization=False,
      #zca_whitening=True,
      rotation_range=10,
      width_shift_range=0.1,
      height_shift_range=0.1,
      zoom_range=0.1,
      horizontal_flip=False,
    )
    print_data_augs('train', datagen_train)
    train_records = gen_fact.get_data(gen_fact.slice_train)
    datagen_train.fit(train_records.image)

    # Augment Validation data
    #datagen_valid = ImageDataGenerator(
    #  featurewise_center=True,
    #  featurewise_std_normalization=True,
    #  #zca_whitening=True,
    #)
    #print_data_augs('validation', datagen_valid)
    #datagen_valid.fit(train_records.image)# use *train* data to fit
    #valid_records = gen_fact.get_data(gen_fact.slice_valid) # but valid to eval
      #validation_data=(
      #  datagen_valid.flow(valid_records.image, valid_records.trueLab,
      #                     batch_size=gen_fact.batch_size)),

    # Train model
    softmax_model.fit_generator(
      datagen_train.flow(train_records.image, train_records.trueLab,
                         batch_size=gen_fact.batch_size),
      steps_per_epoch=gen_fact.train_batches,

      validation_data=gen_fact.get_gen(gen_fact.slice_valid),
      validation_steps=gen_fact.valid_batches,
      epochs=modelstore.epochs, verbose=VERBOSE_TRAIN,
      callbacks=[tensorboard] if all_pixels else None,
    )

    # Save model
    modelstore.save_model(all_pixels=all_pixels)

  def do_one_experiment(rep: int) -> None:
    """Reset random, randomize dataset, train save all_pixel and sparse models.
    """
    # Start new model repetition
    with modelstore.create_repetition(rep):

      # Seed random number generator for this repetition
      random.seed(cfg.data_seeds[rep])
      np.random.seed(cfg.data_seeds[rep])

      # Get image source as new randomized data generator
      gen_fact = dataset.load_gen_factory(rep)

      # Train and save all-pixel model
      print('\nModel with all pixels')
      sparse_ref.use_mask(False)
      train_once(gen_fact, all_pixels=True)

      # Train and save occlude model
      print('\nModel with random occlude area')
      sparse_ref.use_mask(True)
      train_once(gen_fact)

  with ExitStack() as stack:

    # Save and print time
    now = datetime.datetime.now().strftime(cfg.time_format)
    print('\n{}'.format(now), flush=True)

    # Create new model dir under store base
    model_subdir = cfg.model_dir.format(cfg=cfg, now=now)
    savedir = os.path.join(cfg.results_base, cfg.store_base, model_subdir)

    os.makedirs(savedir)

    # Add symlink to model_store
    if cfg.model_symlink_create:
      link = os.path.join(cfg.results_base, cfg.model_base, )
      with suppress(FileNotFoundError):
        os.remove(link)
      os.symlink(model_subdir, link)

    # Start log file
    log = stack.enter_context(open(os.path.join(savedir,
                                                'model_train_log.txt'), 'w'))
    stack.enter_context(redirect_stdout(log)) # fix: never exit context

    # Get dataset, as image source
    dataset = data.restore_store(
      os.path.join(cfg.results_base, cfg.store_base)) # initally for shape

    # Get model store to store models
    modelstore = model.getmodelstore(savedir, dataset.name,
                                     cfg.reps, cfg.occlude, cfg.epochs)

    for rep in range(cfg.reps):

      # Set session for Keras
      sess = stack.enter_context(tf.Session())
      K.set_session(sess)

      # Input placeholder
      place_image = Input(shape=dataset.shape, name='image')

      # Program and CNN models
      _corner_ref, sparse_ref, cnn_logit, occluding_model, softmax_model = (
        make_prog_model(sess, modelstore,
                        dataset.shape, dataset.num_labels,
                        cfg.occlude,
                        place_image))
      optimizer = keras.optimizers.Adadelta()  # not really change anymore
      softmax_model.compile(loss=keras.losses.sparse_categorical_crossentropy,
                            optimizer=optimizer,
                            metrics=['accuracy', confidence])

      # Init tensorflow variables, plot model architecture
      #init = tf.variables_initializer(var_list=[occlude_layer.var_mask])
      #sess.run(init)

      # Debug: Plot models, as graphic and text
      plot_model(cnn_logit,
                 to_file=os.path.join(
                   savedir, 'model{rep}_plot_cnn.png'.format(rep=rep)),
                 show_shapes=True)
      plot_model(occluding_model,
                 to_file=os.path.join(
                   savedir, 'model{rep}_plot_occlude.png'.format(rep=rep)),
                 show_shapes=True)
      softmax_model.summary()

      # Do one experiment
      tensorboard = TensorBoard(
        log_dir=os.path.join(savedir, "logs/{}".format(time()))) #for callback
      do_one_experiment(rep)

      sess.close()

    print('Done.')


if __name__ == '__main__':
  # Run with loaded cfg
  run(cfg)
  print('Done train models.')
