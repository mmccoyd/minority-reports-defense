## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Make occlude_trained prediction and (TODO) grid of occluded predictions. """

#from contextlib import ExitStack
import os

import tensorflow as tf

from config import cfg
import data
import model as models
import prediction

TRAIN_RATIO = 0.9  # must match from earlier... TODO put in config.
DATA_SPARSE = True # True, as it will feed all-present sparses for val/test
BATCH_SIZE = 100  # assuming the validation or test are a multiple of 100

def main(args) -> None:
  """Load images. Load saved models, make predictions for each."""

  #with ExitStack() as stack:
  if True:
    # Data: get builder that was saved
    builder = data.get_builder(cfg, existing=True, train_ratio=TRAIN_RATIO,
                               sparse=DATA_SPARSE)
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

      # Dataset: get data
      valid_ds = builder.as_dataset(rep=0, batch_size=BATCH_SIZE)['validation']

      with predstore.create_repetition(rep):
        # Predictions: make
        preds = tf.nn.softmax(model.predict(valid_ds))
        print(f'Preds shape {preds.shape}, Type: {type(preds)}')

        # Save
        predstore.save_pred(
          rep,
          #names=gen_fact.get_names(slice_eval)[:num_images],
          #all_pixel=all_pixel,
          occlude_trained=preds,
          #grid=grid
          )

if __name__ == '__main__':
  # Run with loaded cfg
  main(cfg)
  print('Done grid predict.')
