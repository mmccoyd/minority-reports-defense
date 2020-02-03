## Copyright (C) 2017, 2018, 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Access to untrained and trained models, for different datasets.

Primary API is through ModelStore class.

Our models add:
- image_size, num_channels, and num_labels for Carlini attack
- inputshape and cnn_name
- model.predict(data) for Carlini attack

ModelStore API so client does not need to know internals. See model/README.md.
"""

import os

import tensorflow as tf
tf.compat.v1.enable_eager_execution()  # Set eager at package before any code

from .store import ModelStore
#from .defended import DefStore


###
# Internal

_CNN_CONF = 'model_cnn.conf'
"""Under models dir: cnn config file."""
