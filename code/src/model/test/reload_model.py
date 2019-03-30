## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Exercise model store creation and model retrieval."""

import os

from tensorflow.keras.layers import Input

from config import cfg

import data
import model
from model.make_prog import make_prog_model

def run(cfg):
  """Get models."""
  # Data store
  dataset = data.restore_store(
    os.path.join(cfg.results_base, cfg.store_base))

  # Restored store, blank model
  model_store = model.getmodelstore(cfg.model_savedir_lnk)
  blank_model = model_store.getblankmodel()

  assert dataset.shape == blank_model.image_shape

  # Plot
  model_store.plot_model(blank_model, 'blank_model_restore.png')

  # Place holders
  place_image = Input(shape=dataset.shape, name='image')
  place_sparse = Input(shape=dataset.shape[:2] + (1,), name='sparse')

  #place_image = Input(shape=blank_model.image_shape, name='image')
  #place_sparse = Input(shape=blank_model.image_shape[:2] + (1,), name='sparse')

  # logit tensor
  cnn_logit, softmox_model = make_prog_model(model_store,
                                             place_image, place_sparse)

if __name__ == '__main__':
  run(cfg)
