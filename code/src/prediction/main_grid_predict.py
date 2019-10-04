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

TRAIN_RATIO = 0.9 # must match from earlier... TODO put in config.
BATCH_SIZE = 100  # assuming the validation or test are a multiple of 100
HACK_GRID_IMG_END = 2

def main(args) -> None:
  """Load images. Load saved models, make predictions for each."""
  #with ExitStack() as stack:
  if True:
    # Data: get builder
    builder = data.get_builder(cfg, existing=True, train_ratio=TRAIN_RATIO,
                               sparse=False)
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
        # Result array. Data.
        all_pixel_preds = np.zeros((num_images, num_labels), np.float16)
        valid_ds = builder.as_dataset(rep=rep, batch_size=BATCH_SIZE)[
          'validation']
        # Predict
        all_pix_predictor = AllPixelPredictor(model_store.model, image_shape)
        for i, (image, _label) in enumerate(valid_ds):
          all_pixel_preds[
            i * BATCH_SIZE:
            (i + 1) * BATCH_SIZE] = all_pix_predictor.predict_batch(image)

        # Grid:
        # Result array
        pred_rows = image_shape[0] - cfg.occlude + 1
        pred_cols = image_shape[1] - cfg.occlude + 1
        grid_preds = np.zeros((num_images, pred_rows, pred_cols, num_labels),
                              np.float16)
        # Data
        valid_ds = builder.as_dataset(rep=rep, batch_size=1)['validation']
        # Predict
        grid_predictor = OccludeGridPredictor(model_store.model, image_shape,
                                              cfg.occlude, num_labels)
        for i, (image, _lab) in enumerate(valid_ds):
          grid_preds[i] = grid_predictor.predict(image)
          if i > HACK_GRID_IMG_END:
            break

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
