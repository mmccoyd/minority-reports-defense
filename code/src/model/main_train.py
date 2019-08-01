## Copyright (C) 2109 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Train models for reps, save, save meta info."""

from contextlib import ExitStack, redirect_stdout
import os

import tensorflow as tf
from tensorflow.keras.callbacks import LearningRateScheduler

from config import cfg
import data2
import model
from model.util import confidence  # as logging metric in training
from util.file import link

BATCH_SZ = 64
VERBOSE_TRAIN = 2 # 0: none,  2: time, results,  1: 2 + batches progress
train_ratio = 0.9
log_file = True

annealer = LearningRateScheduler(lambda ep: 1e-3 * 0.95 ** ep, verbose=0)

def main(cfg):
  with ExitStack() as stack:
    os.mkdir(cfg.model_savedir_new)

    # Start log file
    if log_file:
      log = stack.enter_context(open(os.path.join(cfg.model_savedir_new,
                                                  'model_train_log.txt'), 'w'))
      stack.enter_context(redirect_stdout(log)) # fix: never exit context

    # Data: get builder that was saved
    builder = data2.get_builder(cfg, existing=True, train_ratio=train_ratio,
                                sparse=True)
    print(builder)

    # Model store
    model_store = model.getmodelstore(store_base = cfg.model_savedir_new,
                                      dataset_name = cfg.dataset,
                                      repeats = cfg.reps,
                                      occlude = cfg.occlude,
                                      epochs = cfg.epochs)
    # Link to model store
    if cfg.model_symlink_create:
      link(cfg.results_base, cfg.model_base, cfg.model_subdir)

    # Train
    history = []
    for rep in range(cfg.reps):
      print('\nRep', rep)
      with tf.Graph().as_default():
        sess = tf.compat.v1.keras.backend.get_session()

        # Datasets
        ds_data = builder.as_dataset(rep=rep, batch_size=BATCH_SZ,
                                     augment=True,
                                     #train_rand=True,
                                     #eval_rand=False,
        )

        train_batches = builder.info.splits['train'].num_examples // BATCH_SZ
        train_ds = (ds_data['train'].repeat().prefetch(3))

        eval_batches = builder.info.splits['validation'].num_examples// BATCH_SZ
        eval_ds = ds_data['validation'].prefetch(3)

        # Sanity check data
        #if rep == 0:
          #show_images(sess, train_ds)
          #show_images(sess, eval_ds)

        # Iterators
        train_iter = tf.compat.v1.data.make_initializable_iterator(train_ds)
        eval_iter = tf.compat.v1.data.make_initializable_iterator(eval_ds)
        sess.run([train_iter.initializer, eval_iter.initializer])

        with model_store.create_repetition(rep):
          # Model
          model_ = model_store.getblankmodel()
          model_.compile(optimizer='adam',
                         loss='sparse_categorical_crossentropy',
                         metrics=['accuracy', confidence])

          # Log: Plot models, as graphic and text
          model_store.plot_model(model_.inner_model,
                                 f'model{rep}_plot_cnn.png')
          model_.summary()

          # Train
          fit_hist = model_.fit(train_iter,
                               steps_per_epoch=train_batches,
                               epochs=cfg.epochs,

                               validation_data=eval_iter,
                               validation_steps=eval_batches,
                               callbacks=[annealer],
                               verbose=VERBOSE_TRAIN,
                               )
          history.append(fit_hist)
          model_store.save_model(fit_hist)


if __name__ == '__main__':
  # Run with loaded cfg
  main(cfg)
  print('Done train models.')
