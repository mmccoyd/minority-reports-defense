## Copyright (C) 2017, 2018, 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Make and save arrays of all-pixel and occluded-grid predictions."""

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import imagenet_utils

from config import cfg
import app
import data
import defend
import predict

# TODO HACK as models load as Functional model not as thier specific subclass
def expected_preprocess(image: np.ndarray, label):
  """Process image: From [0 255] RGB -> BGR -> 0-center by channel for ImageNet
  """
  return imagenet_utils.preprocess_input(image, mode='caffe'), label

def main(args) -> None:
  """Load images. Load saved models, make all-pixel and grid predictions.

  Softmax prediction is fairly cheap (even the grid),
    so overwrites any existing work and is stored in
    same store_base as images it is done on.

  Input:
    Models in ../../results<foo>/store_base/.
    Images from either:
    a) restored validation set from saved ratio and train/validation indexes, or
    b) directory of attack images.   TODO

  Output:
    Store, to ../../results/{store_base_foo}/,
    a .npz file with:
    - all_pixel<repeat>: float16 shape: (images, labels)
    - grid<repeat>: float16 shape: (images, predict_cols, predict_rows, labels)
             might be (rows, cols)... TODO fix doc

  Usage:
    $ python3 -m main_predict_grid
  """
  # Data: get builder
  builder = data.get_builder(cfg.dataset, cfg.model_input_size, cfg,
                             existing=True)
  image_shape = builder.info.features['image'].shape
  print('DataBuilder Image shape', image_shape)
  #num_images = builder.info.splits['validation'].num_examples

  # Model: get store
  model_store = app.ModelStore(store_base = cfg.model_savedir_lnk)

  # Pred store:
  predstore = predict.PredStore(cfg.model_savedir_lnk)

  # For each rep
  for rep in cfg.reps:
    with predstore.create_repetition(rep):
      print(f"Databuilder: \n{builder}")

      # Model: Weights and predictor: load
      model_store.load_model(rep, compile=False)
      defender_model = defend.DefenderModel(model_store.model,
                                            cfg.patch,
                                            cfg.occlude,
                                            cfg.stride)
      # Debug
      print('Defender model inner_model')
      defender_model.inner_model.summary()
      model_store.model.summary()
      mod = model_store.model
      print(f'{type(mod).__module__}.{type(mod).__name__}')

      ####
      # All-pixel: Loop on valid_ds, collecting all_pix predicts
      # Data
      print('defender model inner:', type(defender_model.inner_model))
      valid_ds = builder.as_dataset(
        rep=rep,
        batch_size=cfg.pred_batch_sz // cfg.stride, # TODO HACK
        #preproc=defender_model.inner_model.mr_expected_data_preprocess()
        preproc=expected_preprocess  # TODO HACK
      )['validation']
      print('Dataset element spec', valid_ds.element_spec)

      # Result
      all_pix = tf.TensorArray(tf.float16, size=valid_ds.cardinality())
      for i, (image, _label) in valid_ds.enumerate():
        all_pix = all_pix.write(i, defender_model.predict_on_batch(image))
      all_pix = all_pix.concat()

      ####
      # Grid: Loop on valid_ds, collecting grid predicts
      # Data
      valid_ds = builder.as_dataset(
        rep=rep,
        batch_size=cfg.pred_batch_sz // cfg.stride, # TODO HACK
        #preproc=defender_model.inner_model.mr_expected_data_preprocess()
        preproc=expected_preprocess  # TODO HACK
      )['validation']
      if cfg.pred_grid_cnt != -1:
        valid_ds = valid_ds.take(cfg.pred_grid_cnt // cfg.pred_batch_sz)

      # Result
      grid = tf.TensorArray(tf.float16, size=valid_ds.cardinality())
      for i, (image, _label) in valid_ds.enumerate():
        grid = grid.write(i, defender_model.predict_grid_on_batch(image))
      grid = grid.concat()
      print('grid_preds', grid.shape)

      ####
      # Save
      predstore.save_pred(
        rep,
        all_pixel=all_pix,
        grid=grid
        )

if __name__ == '__main__':
  # Run with loaded cfg
  main(cfg)
  print('Done grid predict.')
