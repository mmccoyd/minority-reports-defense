## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Access to untrained and trained models.

Untrained Keras models for different datasets, and factory providing them.

Our models add:
- image_size, num_channels, and num_labels for Carlini attack
- inputshape and cnn_name
- model.predict(data) for Carlini attack

Provides API so client does not need to know internals. See model/README.md.

Internally, stores data as:
  cnn.conf:  shape of data
  train.conf:  trim, obscure, repeat, epochs
  log_train.txt:  with general data after training finishes
  models<repeat>/
    log_train.txt:  accuracy and confidence values
    model_all_pixel:  model trained on full image
    model_ig_tl_r_c:  models image grid top left row col on obscured images
"""
import os.path

import model.modelstore # for ModelStore

# Top Models store base
DEFAULT_STORE_BASE = 'store_base'
"""Default store name where all models are stored. Likely under RESULTS_BASE"""

# Training parameters
DEFAULT_TRIM = None
DEFAULT_REPEATS = 1
DEFAULT_EPOCHS = 1
DEFAULT_OBSCURE = 8

# How many pixels are skipped per iteration
ROW_SKIP = 1
COL_SKIP = 1

def getmodelstore(store_base: str,  # Where to store or was stored
                  dataset_name: str = None, # if new
                  repeats: int = None,  # if new
                  obscure: int = None,  # if new
                  epochs: int = None,):  # if new
  """Factory for model store."""
  return model.modelstore.ModelStore(store_base,
                                     dataset_name=dataset_name, obscure=obscure,
                                     epochs=epochs, repeats=repeats)
###
# Internal storage details

# CNN
_CNN_NAME = 'LeNet'  # Model 'BN' is not suited for small training sets.

# Path names

_MODELS_DIR = 'models'
"""Under store base: Default name for models saved, a dir as it's many files."""

_MODELS = os.path.join(DEFAULT_STORE_BASE, _MODELS_DIR)
"""The default saved models dir. Likely a symlink to a more complex name.
   So ../results/models/models/"""

_CNN_CONF = 'model_cnn.conf'
"""Under models dir: cnn config file."""

_CONF = "model.conf"
"""Under models dir: train config file."""

_REPS_DIR = 'models{rep}'
"""Under models dir: directories with each experiment repetitions results.
   So ../results/models/models_<timestamp>_<args>/models0/"""

# Under Models Rep
_ALL_PIXEL = 'model_all_pixel'
"""Under models rep: model trained on all pixels"""

_OBSCURE = "model_ig_tl_{row}_{col}" # tl = top left row and column
"""Under models rep: model trained on partially obscured pixels"""
