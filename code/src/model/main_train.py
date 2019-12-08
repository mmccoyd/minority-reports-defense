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
from lib.util.file import link

BATCH_SZ = 64
VERBOSE_TRAIN = 2 # 0: none,  2: time, results,  1: 2 + batches progress
log_file = True

loss_object = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
annealer = LearningRateScheduler(lambda ep: 1e-3 * 0.95 ** ep, verbose=0)

def main(cfg):

  def train():
    """Train model on one randomization of data."""
    # Data: get datasets, and number of batches
    data_sets = builder.as_dataset(rep=rep, batch_size=BATCH_SZ,
                                   train_occlude=cfg.train_occlude)
    splits = builder.info.splits

    # Model: get new model
    model = model_store.getblankmodel()

    # Train
    model.compile(optimizer='adam',
                  loss=loss_object,
                  metrics=['accuracy'])
    hist_logger = CSVLogger(
      os.path.join(model_store.models_reps_dir, 'model_occlude.csv'),
      separator='\t')
    print(flush=True)
    model.fit(data_sets['train'].repeat().prefetch(3),
              steps_per_epoch=splits['train'].num_examples // BATCH_SZ,
              epochs=cfg.epochs,

              validation_data=data_sets['validation'].prefetch(3),
              validation_steps=splits['validation'].num_examples // BATCH_SZ,

              callbacks=[annealer, hist_logger],
              verbose=VERBOSE_TRAIN,
    )
    model_store.save_model()

    # Debug
    #print('\nDEBUG:')
    #model_store.load_model(rep) # check we can load


  with ExitStack() as stack:
    os.mkdir(cfg.model_savedir_new)

    # Start log file
    if log_file:
      log = stack.enter_context(open(os.path.join(cfg.model_savedir_new,
                                                  'model_train_log.txt'), 'w'))
      stack.enter_context(redirect_stdout(log)) # fix: never exit context

    # Data: get builder that was saved
    builder = data.get_builder(cfg, existing=True)
    print('Data: Builder\n', builder, '\n')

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
    print('Train ratio:', cfg.train_ratio)
    for rep in range(cfg.reps):
      print('\nRep', rep, flush=True)
      with model_store.create_repetition(rep):
        train()

if __name__ == '__main__':
  print('Eager execution:', tf.executing_eagerly())
  main(cfg)
  print('Done train models.')
