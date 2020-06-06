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

def run(cfg):
  # Dir for model store
  os.makedirs(cfg.model_savedir_new)
  # Add symlink to model store
  link = os.path.join(cfg.results_base, cfg.model_base)
  with suppress(FileNotFoundError):
    os.remove(link)
    os.symlink(cfg.model_subdir, link)

  # Model store, new
  model_store = model.getmodelstore(store_base = cfg.model_savedir_new,
                                    dataset_name = cfg.dataset,
                                    repeats = cfg.reps,
                                    occlude = cfg.occlude,
                                    epochs = cfg.epochs)

  # Blank model(s)
  for dset in ['MNIST', 'MNIST_TINY',]:
    cfg.dataset = dset
    blank_model = model_store.getblankmodel()
    model_store.plot_model(blank_model, dset + '.png')

if __name__ == '__main__':
  run(cfg)
