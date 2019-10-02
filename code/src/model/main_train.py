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

from config import cfg
import data
import model as models
from util.file import link

BATCH_SZ = 64
TRAIN_RATIO = 0.9
VERBOSE_TRAIN = 2 # 0: none,  2: time, results,  1: 2 + batches progress
log_file = True

DATA_SPARSE = True # what data source feeds and model expects

loss_object = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
annealer = LearningRateScheduler(lambda ep: 1e-3 * 0.95 ** ep, verbose=0)

def main(cfg):

  def train():
    """Train model on one randomization of data."""
    # Data: get datasets, and number of batches
    data_sets = builder.as_dataset(rep=rep, batch_size=BATCH_SZ)
    splits = builder.info.splits

    # Model: create new model
    model = model_store.getblankmodel()
    model_store.plot_model(model, f'model{rep}_plot_cnn.png')

    # Train
    model.compile(optimizer='adam',
                  loss=loss_object,
                  metrics=['accuracy'])
    hist_logger = CSVLogger(
      os.path.join(model_store.models_reps_dir, 'model_occlude.csv'),
      separator='\t')
    model.fit(data_sets['train'].repeat().prefetch(3),
              steps_per_epoch=splits['train'].num_examples // BATCH_SZ,
              epochs=cfg.epochs,

              validation_data=data_sets['validation'].prefetch(3),
              validation_steps=splits['validation'].num_examples // BATCH_SZ,

              callbacks=[annealer, hist_logger],
              verbose=VERBOSE_TRAIN,
    )
    model_store.save_model()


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
        train()

if __name__ == '__main__':
  print('Eager execution:', tf.executing_eagerly())
  main(cfg)
  print('Done train models.')
