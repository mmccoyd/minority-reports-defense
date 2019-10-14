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
        # Result array
        all_pixel_preds = np.zeros((num_images, num_labels), np.float16)

        # Data
        valid_ds = builder.as_dataset(rep=rep, batch_size=ALL_BATCH_SIZE)[
          'validation']
        # Predict
        all_pix_predictor = AllPixelPredictor(model_store.model, image_shape)
        for i, (image, _label) in enumerate(valid_ds):
          all_pixel_preds[
            i * ALL_BATCH_SIZE:
            (i + 1) * ALL_BATCH_SIZE] = all_pix_predictor.predict_batch(image)

        # Grid:
        # Data
        valid_ds = builder.as_dataset(rep=rep, batch_size=GRID_BATCH_SIZE)[
          'validation']
        num_batches = num_images // GRID_BATCH_SIZE

        # Predictor
        grid_predictor = OccludeGridPredictor(model_store.model, image_shape,
                                              cfg.occlude, num_labels)
        print(grid_predictor)

        # Result
        result = tf.TensorArray(tf.float16, size=num_batches)
        for i, (image, _label) in valid_ds.enumerate():
          pred_batch = grid_predictor.predict_batch(image)
          result = result.write(i, tf.dtypes.cast(pred_batch, tf.float16))
        grid_preds = result.concat()
        print('grid_preds', grid_preds.shape)

        # Save
        predstore.save_pred(
          rep,
          #names=gen_fact.get_names(slice_eval)[:num_images],
          occlude_trained=all_pixel_preds,
          grid=grid_preds
          )

if __name__ == '__main__':
  # Run with loaded cfg
  print('Eager execution:', tf.executing_eagerly())
  main(cfg)
  print('Done grid predict.')
