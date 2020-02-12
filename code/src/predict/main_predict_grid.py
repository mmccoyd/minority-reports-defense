## Copyright (C) 2017, 2018, 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Make all-pixel prediction and grid of occluded predictions. """

import tensorflow as tf
from tensorflow.compat.v1.data.experimental import cardinality

from config import cfg
import data
import model
import model.ourmodel
import predict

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
  #with ExitStack() as stack:
  if True:
    # Data: get builder
    builder = data.get_builder(cfg, existing=True, sparse=False)
    image_shape = builder.info.features['image'].shape
    num_images = builder.info.splits['validation'].num_examples

    # Model: get store
    model_store = model.ModelStore(store_base = cfg.model_savedir_lnk)

    # Pred store:
    predstore = predict.PredStore(cfg.model_savedir_lnk)

    # For each rep
    for rep in cfg.reps:
      with predstore.create_repetition(rep):

        # Model: Weights and predictor: load
        model_store.load_model(rep)
        our_model = model.ourmodel.OurModel(model_store.model, cfg.occlude)

        ####
        # All-pixel
        # Data
        valid_ds = builder.as_dataset(rep=rep,
                                      batch_size=cfg.pred_batch_sz)['validation']

        # Result
        all_pix = tf.TensorArray(tf.float16, size=cardinality(valid_ds))
        for i, (image, _label) in valid_ds.enumerate():
          all_pix = all_pix.write(i, our_model.predict_all_on_batch(image))
        all_pix = all_pix.concat()

        ####
        # Grid
        # Data
        valid_ds = builder.as_dataset(rep=rep,
                                      batch_size=cfg.pred_batch_sz)['validation']
        if cfg.pred_grid_cnt != -1:
          valid_ds = valid_ds.take(cfg.pred_grid_cnt // cfg.pred_batch_sz)

        # Result
        grid = tf.TensorArray(tf.float16, size=cardinality(valid_ds))
        for i, (image, _label) in valid_ds.enumerate():
          grid = grid.write(i, our_model.predict_grid_on_batch(image))
        grid = grid.concat()
        print('grid_preds', grid.shape)

        ####
        # Save
        predstore.save_pred(
          rep,
          #names=gen_fact.get_names(slice_eval)[:num_images],
          all_pixel=all_pix,
          grid=grid
          )

if __name__ == '__main__':
  # Run with loaded cfg
  main(cfg)
  print('Done grid predict.')
