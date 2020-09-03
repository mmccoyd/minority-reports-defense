## Copyright (C) 2019, 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Train model for each rep, save, save meta info."""

from contextlib import ExitStack, redirect_stdout
import os

import tensorflow as tf
from tensorflow.keras.callbacks import CSVLogger

from config import cfg
import app
import data
import train
from lib.util.file import link

BATCH_SZ = 32   # at 64 get GPU OOM for imagenette
VERBOSE_TRAIN = 2 # 0: none,  2: time (slows), results,  1: 2 + batches progress
LOG_FILE = True  # Text log of progress and details

TRAIN_ACC_LOG = 'model_occlude.csv' # we log epoch accuracy within rep directory

loss_object = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False)
LOG_DIR = '../../results/logs'  # TODO use cfg.results dir as base

# TensorBoard callback
tboard_callback = tf.keras.callbacks.TensorBoard(log_dir = LOG_DIR,
                                                 histogram_freq = 1,
                                                 profile_batch = '500,520')

def main(cfg):
  """Train model for each rep, save, save meta info."""

  def make_client_model():
    """Return client model. TODO: possibly with pretrained weights."""
    client_model = model_store.getblankmodel()

    #client_model.load_pre()
    #print('\nModel loaded')
    #client_model.summary()

    return client_model

  def setups(client_model):
    # Data: get as datasets and number of batches
    preproc = client_model.mr_expected_data_preprocess()
    # pylint: disable=undefined-loop-variable  # rep is defined
    data_sets = builder.as_dataset(rep=rep, batch_size=BATCH_SZ,
                                   preproc=preproc)
    print(f'\nImage preprocessing:\n{preproc.__doc__}\n')

    splits = builder.info.splits

    optimizer=client_model.mr_suggested_optimizer(builder.num_batches(BATCH_SZ))
    print(f'\nClient optimizer: {optimizer.get_config()}\n', flush=True)

    return data_sets, splits, optimizer


  def train_model(client_model, data_sets, splits, optimizer, epochs, log,
                  train_the_pre_trained: bool):
    """Use trainer to train client model."""
    # pylint: disable=too-many-arguments

    # Accuracy logger
    hist_logger = CSVLogger(os.path.join(model_store.models_reps_dir, log),
                            separator='\t')

    # Create trainer
    trainer = train.TrainerModel(data_image_shape,
                                 client_model,
                                 cfg.occlude if cfg.train_use_occlude else 0)
    trainer.mr_set_pretrained_as_trainable(train_the_pre_trained)
    trainer.compile(optimizer=optimizer,
                    loss=loss_object,
                    metrics=['accuracy'])
    print(trainer, flush=True)
    trainer.summary(); print(flush=True)


    # Train
    trainer.fit(
      data_sets['train'].repeat(),
      steps_per_epoch=splits['train'].num_examples // BATCH_SZ,
      epochs=epochs,
      validation_data=(data_sets['validation']
                       .repeat(cfg.train_validation_epochs)),
      validation_steps=(cfg.train_validation_epochs *
                        splits['validation'].num_examples // BATCH_SZ),
      # tfds: MNIST has test, Imagennette has validation
      callbacks=[hist_logger,
      #           # tboard_callback
      ],
      verbose=VERBOSE_TRAIN,
      )

  def evaluate(client_model, datasets):
    trainer = train.TrainerModel(data_image_shape,
                                 client_model,
                                 cfg.occlude if cfg.train_use_occlude else 0)
    trainer.compile(loss=loss_object, metrics=['accuracy'])
    for dset in ['train', 'validation']:
      print(dset,
            trainer.evaluate(datasets[dset].repeat(cfg.train_validation_epochs),
                             verbose=0, return_dict=True))


  with ExitStack() as stack:
    os.mkdir(cfg.model_savedir_new)

    # Start log file
    if LOG_FILE:
      log = stack.enter_context(
        open(os.path.join(cfg.model_savedir_new,
                          'model_train_log.txt'), 'w'))
      stack.enter_context(redirect_stdout(log)) # fix: never exit context

    # Data: get builder that was saved
    builder = data.get_builder(cfg.dataset, cfg.data_image_size, cfg,
                               existing=True)
    data_image_shape = builder.info.features['image'].shape
    print('Data: Builder\n', builder, '\n')

    # Model store, new
    model_store = app.ModelStore(store_base = cfg.model_savedir_new,
                                 client_model_name = cfg.client_model_name,
                                 input_size = cfg.model_input_size,
                                 repeats = cfg.reps,
                                 occlude = cfg.occlude,
                                 epochs = cfg.epochs,)
    # Link to model store
    if cfg.model_symlink_create:
      link(cfg.results_base, cfg.model_base, cfg.model_subdir)

    # Train
    print('Train ratio:', cfg.train_ratio)
    for rep in cfg.reps:
      print('\nRep', rep, flush=True)
      with model_store.create_repetition(rep):
        # Get client model
        client_model = make_client_model()
        client_model.summary()
        #if client_weights:
        #  client_model.set_weights(client_weights)

        data_sets, splits, optimizer = setups(client_model)

        # Before
        #evaluate(client_model, data_sets)

        # Train top layers but not pre-trained conv weights
        if cfg.epochs_head:
          train_model(client_model, data_sets, splits, optimizer,
                      cfg.epochs_head,
                      'model_occlude_head_training.csv', False)
          #evaluate(client_model, data_sets)

          # TODO possible use smaller learning rate after train head

        # Train all weights
        if cfg.epochs:
          train_model(client_model, data_sets, splits, optimizer, cfg.epochs,
                      'model_occlude.csv', True)
          #evaluate(client_model, data_sets)

        # Save client model
        model_store.save_model()



if __name__ == '__main__':
  main(cfg)
  print('Done train models.')
