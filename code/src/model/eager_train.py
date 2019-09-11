## Copyright (C) 2109 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Train models for reps, save, save meta info."""

import os

from scipy.special import softmax
import tensorflow as tf
from tensorflow.keras.callbacks import CSVLogger, LearningRateScheduler

from config import cfg
import data2
import model as models
from model.util import confidence  # as logging metric in training
from util.file import link

NUM_LABELS = 10

BATCH_SIZE = 64
TRAIN_RATIO = 0.2
VERBOSE_TRAIN = 2 # 0: none,  2: time, results,  1: 2 + batches progress

DATA_SPARSE = True

DEBUG = True

def main(cfg):
  """Train model, in eager mode. A bit more verbose to verify eager methods."""

  ###
  # Data: Get batchs of images, labels.
  builder = data2.get_builder(cfg, existing=True, train_ratio=TRAIN_RATIO,
                              sparse=DATA_SPARSE)
  data_sets = builder.as_dataset(rep=0, batch_size=BATCH_SIZE)
  train_batches = builder.info.splits['train'].num_examples // BATCH_SIZE
  eval_batches = builder.info.splits['validation'].num_examples // BATCH_SIZE
  print('Data: Builder\n', builder)

  ###
  # Model
  os.mkdir(cfg.model_savedir_new)
  model_store = models.getmodelstore(store_base = cfg.model_savedir_new,
                                     dataset_name = cfg.dataset,
                                     repeats = cfg.reps,
                                     occlude = cfg.occlude,
                                     epochs = cfg.epochs)
  # Link to model store
  if cfg.model_symlink_create:
    link(cfg.results_base, cfg.model_base, cfg.model_subdir)

  model_store.getblankmodel()
  model = model_store.model

  if DEBUG:
    model_store.plot_model(model, f'model{0}_plot_cnn.png')
    model.summary()

  ###
  # Train
  loss_object = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
  optimizer = tf.keras.optimizers.Adam()

  # Metrics
  train_loss = tf.keras.metrics.Mean(name='train_loss')
  train_acc = tf.keras.metrics.SparseCategoricalAccuracy(name='train_accuracy')
  test_loss = tf.keras.metrics.Mean(name='test_loss')
  test_acc = tf.keras.metrics.SparseCategoricalAccuracy(name='test_accuracy')

  def train_step(images, labels):
    """Train model on data."""
    with tf.compat.v1.GradientTape() as tape:
      # Get logits and loss
      logits = model(images, training=True)
      loss = loss_object(labels, logits)    # TODO regularization loss ??

      # Log
      train_loss(loss)
      train_acc(labels, logits)

    # Apply gradients
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))

  def test_step(images, labels):
    """Evaluate model on data."""
    # Get logits and loss
    logits = model(images)
    t_loss = loss_object(labels, logits)

    # Log
    test_loss(t_loss)
    test_acc(labels, logits)

  def train():
    for epoch in range(cfg.epochs):
      for _, (images, labels) in zip(range(train_batches), data_sets['train']):
        train_step(images, labels)

      for images, labels in data_sets['validation']:
        test_step(images, labels)

      print(f'Epoch {epoch+1} '
            f'Loss: {train_loss.result():6.4f}, '
            f'Accuracy: {train_acc.result()*100:6.2f}, '
            f'Test Loss: {test_loss.result():6.4f}, '
            f'Test Accuracy: {test_acc.result()*100:6.2f}')

      # Reset the metrics for the next epoch
      for metric in [train_loss, train_acc, test_loss, test_acc]:
          metric.reset_states()

  with model_store.create_repetition(0):
    if True:
      train()
    else:
      annealer = LearningRateScheduler(lambda ep: 1e-3 * 0.95 ** ep, verbose=0)
      model.compile(optimizer='adam',
                     loss=loss_object,
                     metrics=['accuracy', confidence])
      hist_logger = CSVLogger(
        os.path.join(model_store.models_reps_dir, 'model_occlude.csv'),
        separator='\t')
      model.fit(data_sets['train'].repeat().prefetch(3),
                steps_per_epoch=train_batches,
                epochs=cfg.epochs,

                validation_data=data_sets['validation'].prefetch(3),
                validation_steps=eval_batches,
                callbacks=[annealer, hist_logger],
                verbose=VERBOSE_TRAIN,
      )

  model_store.save_weights()



if __name__ == '__main__':
  print('Eager execution:', tf.executing_eagerly())
  main(cfg)
  print('Done eager main.')
