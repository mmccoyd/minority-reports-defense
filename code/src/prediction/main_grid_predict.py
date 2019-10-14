## Copyright (C) 2017, 2018, 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Make all-pixel prediction and (TODO) grid of occluded predictions. """

#from contextlib import ExitStack
import os

import numpy as np
import tensorflow as tf
tf.compat.v1.enable_eager_execution()
from tensorflow.data import Dataset

from config import cfg
import data
from functions.functions import AllPixelPredictor, OccludeGridPredictor
import model as models
import prediction

ALL_BATCH_SIZE = 100  # assuming the validation or test are a multiple of 100
GRID_BATCH_SIZE = 10

def main(args) -> None:
  """Load images. Load saved models, make predictions for each."""
  #with ExitStack() as stack:
  if True:
    # Data: get builder
    builder = data.get_builder(cfg, existing=True, sparse=False)
    image_shape = builder.info.features['image'].shape
    num_labels = builder.info.features['label'].num_classes
    num_images = builder.info.splits['validation'].num_examples

    # Model: get store
    model_store = models.ModelStore(store_base = cfg.model_savedir_lnk)

    # Pred store:
    predstore = prediction.PredStore(cfg.model_savedir_lnk)

    # For each rep
    for rep in range(cfg.reps):
      with predstore.create_repetition(rep):

        # Model: Weights and predictor: load
        model_store.load_model(rep)

        # All-pixel:
        # Data
        batch_size = cfg.pred_all_batch_sz
        valid_ds = builder.as_dataset(
          rep=rep, batch_size=batch_size)['validation']

        # Predictor
        all_pix_predictor = AllPixelPredictor(model_store.model, image_shape)

        # Result
        all_pix = tf.TensorArray(tf.float16, size=num_images // batch_size)
        for i, (image, _label) in valid_ds.enumerate():
          pred_batch = all_pix_predictor.predict_batch(image)
          all_pix = all_pix.write(i, tf.dtypes.cast(pred_batch, tf.float16))
        all_pix = all_pix.concat()

        # Grid:
        # Data
        valid_ds = builder.as_dataset(
          rep=rep, batch_size=cfg.pred_grid_batch_sz)['validation']
        num_batches = num_images // cfg.pred_grid_batch_sz
        if cfg.pred_grid_cnt != -1:
          num_batches = cfg.pred_grid_cnt // cfg.pred_grid_batch_sz
          valid_ds = valid_ds.take(num_batches)

        # Predictor
        grid_predictor = OccludeGridPredictor(model_store.model, image_shape,
                                              cfg.occlude, num_labels)
        print(grid_predictor)

        # Result
        grid = tf.TensorArray(tf.float16, size=num_batches)
        for i, (image, _label) in valid_ds.enumerate():
          pred_batch = grid_predictor.predict_batch(image)
          grid = grid.write(i, tf.dtypes.cast(pred_batch, tf.float16))
        grid = grid.concat()
        print('grid_preds', grid.shape)

        # Save
        predstore.save_pred(
          rep,
          #names=gen_fact.get_names(slice_eval)[:num_images],
          occlude_trained=all_pix,
          grid=grid
          )

if __name__ == '__main__':
  # Run with loaded cfg
  print('Eager execution:', tf.executing_eagerly())
  main(cfg)
  print('Done grid predict.')
