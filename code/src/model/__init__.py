## Copyright (C) 2017, 2018, 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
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
"""

import os

import model.store

# Top Models store base
DEFAULT_STORE_BASE = 'store_base'
"""Default store name where all models are stored. Likely under RESULTS_BASE"""

# Training parameters
DEFAULT_TRIM = None
DEFAULT_REPEATS = 1
DEFAULT_EPOCHS = 1
DEFAULT_OCCLUDE = 8

DEFAULT_TRIM_GTSRB = None
DEFAULT_OCCLUDE_GTSRB = 12

# How many pixels are skipped per iteration
ROW_SKIP = 1
COL_SKIP = 1

DEBUG = True

def getmodelstore(store_base: str,  # Where to store or was stored
                  dataset_name: str = None, # if new
                  repeats: int = None,  # if new
                  occlude: int = None,  # if new
                  epochs: int = None,):  # if new
  """Factory for model store."""
  return model.store.ModelStore(store_base, dataset_name=dataset_name,
                                occlude=occlude,
                                epochs=epochs, repeats=repeats)


###
# Internal storage details

# Path names

#_MODELS_DIR = 'models'
#"""Under store base: Default name for models saved, a dir as it's many files"""

#_MODELS = os.path.join(DEFAULT_STORE_BASE, _MODELS_DIR)
#"""The default saved models dir. Likely a symlink to a more complex name.
#   So ../results/models/models/"""
