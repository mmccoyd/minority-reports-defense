## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Fashion MNIST as image, label; image [-.5, .5], label int.

load_data(trim):
  returns trimmed list of train images/labels [-.5, .5], and test images/labels
  as (x_train, y_train), (x_test, y_test)

Dataset constants.
"""

from typing import Tuple
import numpy as np  # For np.ndarray

import tensorflow.keras.datasets.fashion_mnist
from data.util import make_float  # dictates returned pixel range

NAME = 'FASHION'
SHAPE = (28, 28, 1) # rows, columns, channels
NUM_LABELS = 10
NUM_TRAIN = 60000
NUM_TEST = 10000
REC_TYPE = [  # Use list as using dictionary triggers some bug, overwrites id
  ('id', 'u4'), # 'S5'),  # strings '    0' .. '59999', and '60000' .. '69999')
  ('trueLab', 'u1'),  # 0 .. 9 labels, could do string, but hots are sequential
  ('name', np.unicode_, 9), #c3_i69999 for class, id
  ('image', 'f4', SHAPE),  # [-0.5, 0.5] floats
]

def load_data(train_trim: int = None
             ) -> Tuple[Tuple[np.ndarray, np.ndarray],
                        Tuple[np.ndarray, np.ndarray]]:
  """
  Return mnist datasets, as [PX_MIN, PX_MAX], presumably [-0.5, 0.5].

  Can specify to only use some of the train/validate data set.

  Returns:
    ((x_train, y_train), (x_test, y_test))  trimmed to front of train dataset.

    MNIST images shape (<num images>, <num ROWS>, <num COLS>, <num Channel>=1).
  """
  train_range = slice(None, train_trim)

  # Get as uint8  0..255
  (x_train, y_train), (x_test, y_test) = (
    tensorflow.keras.datasets.fashion_mnist.load_data())

  # Return as [-0.5, 0.5]
  return ((make_float(x_train[train_range]), y_train[train_range]),
          (make_float(x_test), y_test))
