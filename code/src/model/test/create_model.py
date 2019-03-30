## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Exercise model store creation. Should be close clone of train model"""

from contextlib import suppress
import os

from tensorflow.keras.layers import Input

from config import cfg

import model
from model.make_prog import make_prog_model

def run(cfg):
  # Dir for model store
  os.makedirs(cfg.model_savedir_new)
  # Add symlink to model store
  link = os.path.join(cfg.results_base, cfg.model_base)
  with suppress(FileNotFoundError):
    os.remove(link)
    os.symlink(cfg.model_subdir, link)

  # New store
  print('\nNew Store\n')
  model_store = model.getmodelstore(
    cfg.model_savedir_new, cfg.dataset, cfg.reps, cfg.occlude, cfg.epochs)

  # Blank model(s)
  for dset in ['MNIST', 'MNIST_TINY',]:
    cfg.dataset = dset
    blank_model = model_store.getblankmodel()
    model_store.plot_model(blank_model, dset + '.png')

  # Place holders
  place_image = Input(shape=blank_model.image_shape, name='image')
  place_sparse = Input(shape=blank_model.image_shape[:2] + (1,), name='sparse')

  # logit tensor
  cnn_logit, softmox_model = make_prog_model(model_store,
                                             place_image, place_sparse)

if __name__ == '__main__':
  run(cfg)
