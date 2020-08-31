## Copyright (C) 2019, 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Train model for each rep, save, save meta info. Additional train existing."""

from contextlib import ExitStack, redirect_stdout
import os

import tensorflow as tf
from tensorflow.keras.callbacks import CSVLogger

from config import cfg
import app
import data
import train

BATCH_SZ = 32
VERBOSE_TRAIN = 2 # 0: none,  2: time, results,  1: 2 + batches progress
LOG_FILE = True

loss_object = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
LOG_DIR = '../../results/logs'  # TODO use cfg.results dir as base

def main(cfg):
  """Train model for each rep, save, save meta info. Plus train existing."""

  def setups(client_model):
    # Data: get as datasets and number of batches
    # pylint: disable=undefined-loop-variable  # rep is defined
    data_sets = builder.as_dataset(rep=rep, batch_size=BATCH_SZ,
                                   data_gen_args=client_model.data_gen_args)
    splits = builder.info.splits

    optimizer=client_model.suggested_optimizer(builder.num_batches(BATCH_SZ))

    return data_sets, splits, optimizer


  def train_model(client_model, data_sets, splits, optimizer, epochs, log,
                  conv_trainable: bool, client_weights = None):
    """Use trainer to train client model."""
    # pylint: disable=too-many-arguments

    # CSV accuracy logger
    hist_logger = CSVLogger(
      os.path.join(model_store.models_reps_dir, log),
      separator='\t')

    # Create a TensorBoard callback
    tboard_callback = tf.keras.callbacks.TensorBoard(log_dir = LOG_DIR,
                                                     histogram_freq = 1,
                                                     profile_batch = '500,520')

    trainer = train.TrainerModel(data_image_shape,
                                 client_model,
                                 cfg.occlude if cfg.train_use_occlude else 0)
    trainer.compile(
      optimizer=optimizer,
      loss=loss_object,
      metrics=['accuracy'])

    print('\nTrainer Model')
    trainer.summary()

    client_model.set_conv_trainable(conv_trainable)
    if client_weights:
      client_model.set_weights(client_weights)

    print('\nModel in trainer')
    client_model.summary()

    trainer.fit(
      data_sets['train'].repeat(),
      steps_per_epoch=splits['train'].num_examples // BATCH_SZ,
      epochs=epochs,
      validation_data=data_sets['validation'],
      validation_steps=splits['validation'].num_examples // BATCH_SZ,
      callbacks=[hist_logger, tboard_callback],
      verbose=VERBOSE_TRAIN,
      )

  with ExitStack() as stack:
    os.mkdir(cfg.model_savedir_new)

    # Start log file
    if LOG_FILE:
      log = stack.enter_context(
        open(os.path.join(cfg.model_savedir_new,
                          'model_train_log_occ.txt'), 'w'))
      stack.enter_context(redirect_stdout(log)) # fix: never exit context

    # Data: get builder that was saved
    builder = data.get_builder(cfg, existing=True)
    print('Data: Builder\n', builder, '\n')

    # Model: get store
    model_store = app.ModelStore(store_base = cfg.model_savedir_lnk)

    # Train
    print('Train ratio:', cfg.train_ratio)
    for rep in cfg.reps:
      print('\nRep', rep, flush=True)
      with model_store.create_repetition(rep):
        # Model: Weights and predictor: load
        client_model = model_store.getblankmodel()
        model_store.load_model(rep)

        data_sets, splits, optimizer = setups(client_model)

        # Train both conv and dense
        train_model(client_model, data_sets, splits, optimizer,
                    cfg.epochs_occluded,
                    'model_occlude3.csv', True, None)

        # Save client model
        model_store.save_model()



if __name__ == '__main__':
  main(cfg)
  print('Done train models.')
