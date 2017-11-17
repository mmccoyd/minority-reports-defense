## mnist.py -- MNIST images/labels, maybe train trimmed to initial images
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Get and provide access to MNIST dataset.
"""

from typing import Tuple
import kerasmods.mnist
from data.util import make_float

# For data types
import numpy as np

def load_data(train_trim: int = None) -> Tuple[np.ndarray, np.ndarray]:
  """
  Return mnist datasets, as [PX_MIN, PX_MAX], presumably [-0.5, 0.5].

  Can specify to only use some of the train/validate data set.

  Returns:
    ((x_train, y_train), (x_test, y_test))  trimmed to front of train dataset.
    MNIST images shape (<num images>, <num ROWS>, <num COLS>, 1).
  """
  train_range = slice(None, train_trim)

  # Get as uint8
  (x_train, y_train), (x_test, y_test) = kerasmods.mnist.load_data()

  # Return as [-0.5, 0.5]
  return ((make_float(x_train[train_range]), y_train[train_range]),
          (make_float(x_test), y_test))
