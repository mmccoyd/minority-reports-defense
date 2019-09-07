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

import tensorflow as tf
tf.compat.v1.enable_eager_execution()  # Set eager at package before any code

import model.store

# Top Models store base
#DEFAULT_STORE_BASE = 'store_base'
#"""Default store name where all models are stored. Likely under RESULTS_BASE"""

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
