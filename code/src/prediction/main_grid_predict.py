## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Make occlude_trained prediction and (TODO) grid of occluded predictions. """

#from contextlib import ExitStack
import os

import numpy as np
import tensorflow as tf
from tensorflow.data import Dataset

from config import cfg
import data
import model as models
import prediction

TRAIN_RATIO = 0.9  # must match from earlier... TODO put in config.
BATCH_SIZE = 100  # assuming the validation or test are a multiple of 100

def main(args) -> None:
  """Load images. Load saved models, make predictions for each."""

  #with ExitStack() as stack:
  if True:

    # Data: get builder
    builder = data.get_builder(cfg, existing=True, train_ratio=TRAIN_RATIO,
                               sparse=True)
    shape_image = builder.info.features['image'][0].shape
    num_labels = builder.info.features['label'].num_classes
    num_images = builder.info.splits['validation'].num_examples
    print('Data: Builder\n', builder)

    # Model: get store
    model_store = models.ModelStore(store_base = cfg.model_savedir_lnk)

    # Pred store:
    predstore = prediction.PredStore(cfg.model_savedir_lnk)

    # For each rep
    for rep in range(cfg.reps):

      # Weights: load
      model_store.getblankmodel()
      model_store.load_weights(rep=rep)
      model = model_store.model

      with predstore.create_repetition(rep):
        # Occlude_trained: predict
        valid_ds = builder.as_dataset(rep=0, batch_size=BATCH_SIZE)[
          'validation']
        full = tf.nn.softmax(model.predict(valid_ds))
        print(f'Preds shape {full.shape}, Type: {type(full)}')

        # Grid: setup
        pred_rows = shape_image[0] - cfg.occlude + 1
        pred_cols = shape_image[1] - cfg.occlude + 1
        grid = np.zeros((pred_rows, pred_cols, num_images, num_labels),
                        np.float16)


        # Grid: predict for each
        if False: # disable
          # Hack, to limit memory leak
          pred_rows, pred_cols = 2, 2

          for row in range(0, pred_rows):
            print('\nrow {}: '.format(row), end='', flush=True)
            for col in range(0, pred_cols):
              valid_ds = builder.as_dataset(rep=rep, batch_size=BATCH_SIZE,
                                            occlude_corner=(row, col),
                                            eval_occlude=True)['validation']
              grid[row, col, :, :] = tf.nn.softmax(model.predict(valid_ds))
              print('.', end='', flush=True)

        # Save
        predstore.save_pred(
          rep,
          #names=gen_fact.get_names(slice_eval)[:num_images],
          occlude_trained=full,
          grid=grid
          )

if __name__ == '__main__':
  # Run with loaded cfg
  main(cfg)
  print('Done grid predict.')
