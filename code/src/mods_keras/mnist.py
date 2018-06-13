# Copyright 2015 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

# From
#   tensorflow/contrib/keras/python/keras/datasets/mnist.py
# mjm: add cache_dir to data call

# Copying from Keras docs
# Returns:
# 2 tuples:
# x_train, x_test:
#  uint8 array of grayscale image data with shape (num_samples, 28, 28).
# y_train, y_test:
#  uint8 array of digit labels (integers in range 0-9) with shape (num_samples,)

"""MNIST handwritten digits classification dataset.
"""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import numpy as np

from tensorflow.contrib.keras.python.keras.utils.data_utils import get_file


def load_data(path='mnist.npz', cache_dir='../../data'):# mjm # TODO Not cache??
  """Loads the MNIST dataset.
  Arguments:
      path: path where to cache the dataset locally
          (relative to ~/.keras/datasets).
  Returns:
      Tuple of Numpy arrays: `(x_train, y_train), (x_test, y_test)`.
  """
  path = get_file(
    path, origin='https://s3.amazonaws.com/img-datasets/mnist.npz',
    cache_dir=cache_dir  # mjm
  )
  data = np.load(path)
  x_train = data['x_train']
  y_train = data['y_train']
  x_test = data['x_test']
  y_test = data['y_test']
  data.close()
  return (x_train, y_train), (x_test, y_test)
