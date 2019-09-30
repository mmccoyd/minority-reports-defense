## Copyright (C) 2109 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Train models for reps, save, save meta info."""

from contextlib import ExitStack, redirect_stdout
import os
import gc

import tensorflow as tf
import tensorflow.keras.backend as K
from tensorflow.keras.callbacks import CSVLogger, LearningRateScheduler
from tensorflow.keras.metrics import SparseCategoricalAccuracy

from config import cfg
import data
import model as models
from model.util import confidence  # as logging metric in training
from util.file import link

BATCH_SZ = 64
TRAIN_RATIO = 0.9
VERBOSE_TRAIN = 2 # 0: none,  2: time, results,  1: 2 + batches progress
log_file = True

DATA_SPARSE = True # what data source feeds and model expects

# Metrics

loss_object = tf.keras.losses.SparseCategoricalCrossentropy()
annealer = LearningRateScheduler(lambda ep: 1e-3 * 0.95 ** ep, verbose=0)
optimizer = tf.keras.optimizers.Adam()

class Trainer(object):
  def __init__(self, model):
    self.model = model

    # Metrics
    self.train_loss = tf.keras.metrics.Mean(name='train_loss')
    self.train_acc = SparseCategoricalAccuracy(name='train_accuracy')
    self.test_loss = tf.keras.metrics.Mean(name='test_loss')
    self.test_acc = SparseCategoricalAccuracy(name='test_accuracy')

    # Logger
    self.hist_logger = CSVLogger(
      os.path.join(model_store.models_reps_dir, 'model_occlude.csv'),
      separator='\t')
    self.hist_logger.set_model(model)

  @tf.function
  def train_step(self, images, labels):
    """Train model on data."""
    with tf.GradientTape() as tape:
      # Get predictions and loss
      predictions = tf.nn.softmax(self.model(images))
      loss = loss_object(labels, predictions)

    # Apply gradients
    gradients = tape.gradient(loss, self.model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))

    # Log
    self.train_loss(loss)
    self.train_acc(labels, predictions)

  @tf.function
  def test_step(self, images, labels):
    """Evaluate model on data."""
    # Get predictions and loss
    predictions = tf.nn.softmax(self.model(images))
    loss = loss_object(labels, predictions)

    # Log
    self.test_loss(loss)
    self.test_acc(labels, predictions)

  def log(self, epoch):
    """Record end of epoch stats."""
    # Get and reset stats
    stats = {
      acc: self.train_acc.result() * 100, loss: self.train_loss.result(),
      val_acc: self.test_acc.result() * 100, val_loss: self.test_loss.result()}
    for met in [self.train_loss, self.train_accuracy,
                self.test_loss, self.test_accuracy]:
      met.reset_states()

    # Print
    template = ('Epoch {}, Loss: {}, Accuracy: {},'
                'Test Loss: {}, Test Accuracy: {}')
    #print(template.format(epoch+1, )
    # Reset metrics for next epoch

    # Log
    self.hist_logger.on_epoch_end(epoch, stats)


def main(cfg):
  with ExitStack() as stack:
    os.mkdir(cfg.model_savedir_new)

    # Start log file
    if log_file:
      log = stack.enter_context(open(os.path.join(cfg.model_savedir_new,
                                                  'model_train_log.txt'), 'w'))
      stack.enter_context(redirect_stdout(log)) # fix: never exit context

    # Data: get builder that was saved
    builder = data.get_builder(cfg, existing=True, train_ratio=TRAIN_RATIO,
                               sparse=DATA_SPARSE)
    print('Data: Builder\n', builder)

    # Model store, new
    model_store = models.ModelStore(store_base = cfg.model_savedir_new,
                                    dataset_name = cfg.dataset,
                                    repeats = cfg.reps,
                                    occlude = cfg.occlude,
                                    epochs = cfg.epochs)
    # Link to model store
    if cfg.model_symlink_create:
      link(cfg.results_base, cfg.model_base, cfg.model_subdir)

    # Train
    print('Train ratio:', TRAIN_RATIO)
    for rep in range(cfg.reps):
      print('\nRep', rep)
      with model_store.create_repetition(rep):
        # Data: get datasets, and number of batches
        data_sets = builder.as_dataset(rep=rep, batch_size=BATCH_SZ)
        train_ds = data_sets['train'].repeat().prefetch(3)
        eval_ds = data_sets['validation'].prefetch(3)
        train_batches = builder.info.splits['train'].num_examples // BATCH_SZ
        eval_batches = builder.info.splits['validation'].num_examples// BATCH_SZ

        # Model: create new model
        model = model_store.getblankmodel()
        model_store.plot_model(model, f'model{self.current_rep}_plot_cnn.png')
        trainer = Trainer(model)

        for epoch in range(cfg.epochs):
          # Train
          for _, (images, labels) in zip(range(train_batches), train_ds):
            trainer.train_step(images, labels)
          # Evaluatate
          for test_images, test_labels in eval_ds:
            trainer.test_step(test_images, test_labels)
          # Log
          trainer.log()

        model_store.save_weights()
        #print('Mem use: ', psutil.virtual_memory().used / 2 ** 30)

if __name__ == '__main__':
  print('Eager execution:', tf.executing_eagerly())
  main(cfg)
  print('Done train models.')
