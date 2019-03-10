## Copyright (C) 2017, 2018, 2109 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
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
 manually symlinked saved models you like from.

Config read from config.cfg:
  epochs, occlude, ...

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

from collections import defaultdict
from contextlib import ExitStack, redirect_stdout, suppress
import os
import random
from time import time
from typing import Tuple

from wrapt import decorator
import tensorflow as tf
tf.set_random_seed(0)
import tensorflow.keras
from tensorflow.keras import backend as K
from tensorflow.keras.callbacks import TensorBoard
from tensorflow.keras.layers import Input
#from tensorflow.keras.preprocessing.image import ImageDataGenerator

import numpy as np  # to set seed
import pandas as pd
import matplotlib.pyplot as plt

from config import cfg

import data
import model
from model.make_prog import make_prog_model
from model.util import confidence  # as logging metric in training
from util.tensor import _d_print


VERBOSE_TRAIN = 2 # 0: none,  2: time, results,  1: 2 + batches progress
VERBOSE_EVAL = 0

DEBUG = True


class Stats(dict):
  """Report how stat changes between epochs and repetitions."""

  def __init__(self):
    self.models = ['occlude', 'all']
    for model in self.models:
      self[model] = {}

  def add(self, model: str, acc_list: list) -> None:
    """Add stat_list to dict model, under new repetiton key.

    Builds: self[<model>] = {<rep>: [s0, s1, s2, ...]}
    """
    # Add acc_list to [model][rep]
    model_dict = self[model]
    model_dict[len(model_dict)] = acc_list

    # Print acc list with rolling mean/sdv
    series = pd.Series(acc_list)
    roll = series.rolling(3)
    print(pd.DataFrame({'acc': acc_list,
                        'mean': roll.mean(), 'std': roll.std()}))

  def report(self, store_base):
    legend = []
    for model in self.models:
      print(model)
      reps = len(self[model])
      frame = pd.DataFrame(self[model])
      frame = frame.assign(mean=frame.mean(axis=1),
                           median=frame.median(axis=1),
                           std=frame.std(axis=1))
      for rep in range(reps):
        frame['{}_r_mean'.format(rep)] = frame[rep].rolling(3).mean()
        frame['{}_r_std'.format(rep)] = frame[rep].rolling(3).std()
      print(frame)

      # Plot training & validation accuracy values
      plt.errorbar(frame.index, 'mean', yerr='std', data=frame,
                   capsize=4, # error bar properties
      )
      legend.append(model)

    plt.title('Model accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(legend, loc='upper left')
    plt.savefig(os.path.join(store_base, 'plt_acc.png'))
    plt.show()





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

  @decorator
  def log_decorator(wrapped, instance, args, kwargs):
    """Log accuracy and time to train model."""
    def _arguments(arg1, *_args, **_kwargs):
        return (arg1)
    gen_fact = _arguments(*args, **kwargs)

    _timestart = time()

    wrapped(*args, **kwargs)

    # Log accuracies as exit
    assert softmax_model.metrics_names[1] == 'acc'
    assert softmax_model.metrics_names[2] == 'confidence'

    train_metrics = softmax_model.evaluate(
      gen_fact.get_dataset(gen_fact.slice_train).make_one_shot_iterator(),
      steps = gen_fact.train_batches,
      verbose=VERBOSE_EVAL)
    val_metrics = softmax_model.evaluate(
      gen_fact.get_dataset(gen_fact.slice_valid).make_one_shot_iterator(),
      steps = gen_fact.valid_batches,
      verbose=VERBOSE_EVAL)

    print(('Train acc: {t_a:7.5f} '
             'Validation acc: {v_a:7.5f}  con: {v_c:7.5f} '
           'Took {time:5.0f} seconds').format(
             t_a=train_metrics[1],
             v_a=val_metrics[1], v_c=val_metrics[2], time=time()-_timestart),
          flush=True)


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

    # Train model
    history = softmax_model.fit_generator(
      datagen_train.flow(train_records.image, train_records.trueLab,
                         batch_size=gen_fact.batch_size),
      steps_per_epoch=gen_fact.train_batches,

      validation_data=gen_fact.get_gen(gen_fact.slice_valid),
      validation_steps=gen_fact.valid_batches,
      epochs=modelstore.epochs, verbose=VERBOSE_TRAIN,
      callbacks=[tensorboard] if all_pixels else None,
    )
    print('\n{}'.format(pd.DataFrame(history.history)[sorted(history.history)]))

    # Save model and accuracy
    modelstore.save_model(all_pixels=all_pixels)
    stats.add('all' if all_pixels else 'occlude',
              history.history['val_acc'])

  def do_one_experiment(rep: int) -> None:
    """Reset random, randomize dataset, train save all_pixel and sparse models.
    """
    # Start new model repetition
    with modelstore.create_repetition(rep):

      # Seed random number generator for this repetition
      random.seed(cfg.data_seeds[rep])
      np.random.seed(cfg.data_seeds[rep])

      # Get image source as new randomized data generator
      gen_fact = dataset.get_gen_factory(rep)

      # Train and save all-pixel model
      print('\nModel trained with all pixels')
      sparse_ref.set_size(0)
      train_once(gen_fact, all_pixels=True)


      # Train and save occlude model
      print('\nModel trained with random occlude areas')
      sparse_ref.set_size(cfg.occlude)
      train_once(gen_fact)


  with ExitStack() as stack:
    # Create new model dir under store base
    os.makedirs(cfg.model_savedir)

    # Add symlink to model_store
    if cfg.model_symlink_create:
      link = os.path.join(cfg.results_base, cfg.model_base)
      with suppress(FileNotFoundError):
        os.remove(link)
      os.symlink(cfg.model_subdir, link)

    # Start log file
    log = stack.enter_context(open(os.path.join(cfg.model_savedir,
                                                'model_train_log.txt'), 'w'))
    stack.enter_context(redirect_stdout(log)) # fix: never exit context

    # Get dataset, as image source
    dataset = data.restore_store(
      os.path.join(cfg.results_base, cfg.store_base)) # initally for shape

    # Get model store to store models
    modelstore = model.getmodelstore(cfg.model_savedir, dataset.name,
                                     cfg.reps, cfg.occlude, cfg.epochs)

    # Accuracy stats reporting
    stats = Stats()

    for rep in range(cfg.reps):

      # Set session for Keras
      sess = stack.enter_context(tf.Session(
        #config=tf.ConfigProto(log_device_placement=True)
      ))
      K.set_session(sess)

      # Input placeholder
      place_image = Input(shape=dataset.shape, name='image')

      # Program and CNN models
      _corner_ref, sparse_ref, cnn_logit, occluding_model, softmax_model = (
        make_prog_model(sess, modelstore,
                        dataset.shape, dataset.num_labels,
                        cfg.occlude,
                        place_image))
      optimizer = tensorflow.keras.optimizers.Adadelta()  # not really change anymore
      softmax_model.compile(loss=tensorflow.keras.losses.sparse_categorical_crossentropy,
                            optimizer=optimizer,
                            metrics=['accuracy', confidence])

      # Init tensorflow variables, plot model architecture
      #init = tf.variables_initializer(var_list=[occlude_layer.var_mask])
      #sess.run(init)

      # Debug: Plot models, as graphic and text
      modelstore.plot_model(cnn_logit,
                            'model{rep}_plot_cnn.png'.format(rep=rep))
      modelstore.plot_model(occluding_model,
                            'model{rep}_plot_occlude.png'.format(rep=rep))
      softmax_model.summary()

      # Do one experiment
      tensorboard = TensorBoard(
        log_dir=os.path.join(cfg.model_savedir,
                             "logs/{}".format(time()))) #callback
      do_one_experiment(rep)

      sess.close()

    stats.report(modelstore.store_base)
    print('Done.')


if __name__ == '__main__':
  # Run with loaded cfg
  run(cfg)
  print('Done train models.')
