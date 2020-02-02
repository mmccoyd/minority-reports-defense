## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>,
##		       	    Neil Shah <neilshah430@berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
MNIST_PRED as image, label. Image softmax. Label one hot [benign, attack].

load_data() from benign and attack store, default one hot the labels.
  return (x_train, y_train), (x_test, y_test), one hot label [benign, attack].

Dataset constants.
"""

from typing import Tuple

import numpy as np  # For np.ndarray

import prediction

DEBUG = True

TRIM_BENIGN = 502   # <n> or None   # How much to trim down benign samples

NAME = 'MNIST_PRED'
SHAPE = (25, 25, 5)  # 21 x 21 MNIST pred grid  + 2 padding on all sides
NUM_LABELS = 2
# NUM_TRAIN = 60000
# NUM_TEST = 10000
REC_TYPE = [  # Same as MNIST though ranges differ
  ('id', 'u4'), # 'S5'),  # strings '    0' .. '???', and '???' .. '???')
  ('trueLab', 'u1'),  # 0=benign, 1=attack
  ('image', 'f4', SHAPE),  # [0, 1] softmax as floats
]

DEFAULT_GET_REPETITION = 0
# Always get repetition 0 from prediction datastores, not multi input data sets

def load_data(prediction_base: str, attack_base: str,
              one_hot: bool = True # convert softmax data to one hot
              )-> Tuple[Tuple[np.ndarray, np.ndarray],
                        Tuple[np.ndarray, np.ndarray]]:
  """Return mnist_pred softmax grid 'image', one hot label [benign, attack]

  Return: ((x_train, y_train), (x_test, y_test)), image shape (21, 21, 10).
  Default to one hot labels of [benign, attack]; can return as int label [0, 1]
  0=benign, 1=attack.
  """

  # Get stores
  benign_store = prediction.get_store(prediction_base)
  attack_store = prediction.get_store(attack_base)

  # Get grids
  benign_pred_grid = benign_store.get_pred(DEFAULT_GET_REPETITION,
                                           prediction.Part.whole)[:TRIM_BENIGN]
  attack_pred_grid = attack_store.get_pred(DEFAULT_GET_REPETITION,
                                           prediction.Part.whole)
  assert benign_pred_grid.shape[1:] == attack_pred_grid.shape[1:]
  print('set_minst_pred attack ratio: benign: {}, attack: {}'.format(
    benign_pred_grid.shape[0], attack_pred_grid.shape[0]), flush=True)

  # Stick predicts together. Label first part 0=benign, second part 1=attack.
  x_train = np.concatenate((benign_pred_grid, attack_pred_grid), axis=0)
  y_train = np.concatenate((np.zeros(benign_pred_grid.shape[0], dtype=np.int8),
                            np.ones(attack_pred_grid.shape[0], dtype=np.int8)),
                           axis=0)
  assert x_train.shape[0] == y_train.shape[0], (x_train.shape, y_train.shape)
  assert y_train[0] != y_train[-1], ('labels', y_train[0], y_train[-1])
  if DEBUG:
    print('set_mnist_pred shapes, x_train: {}, y_train: {}'.format(
      x_train.shape, y_train.shape), flush=True)
    print('set_mnist_pred labels y_train[0]: {}, y_train[-1]: {}'.format(
      y_train[0], y_train[-1]))

  # One hot the predictions if needed
  print('set_mnist_pred:', 'One hot' if one_hot else 'Softmax', flush=True)
  if one_hot:
    num_softmax = x_train.shape[-1]
    x_train = np.argmax(x_train, axis=3)
    if DEBUG:
      print('set_mnist_pred argmax shape, x_train: {}'.format(
        x_train.shape), flush=True)

    x_train = np.eye(num_softmax)[x_train]
    if DEBUG:
      print('set_mnist_pred one hot shape, x_train: {}'.format(
        x_train.shape), flush=True)

  # No test data for now, so use None
  x_test = None
  y_test = None

  return ((x_train, y_train), (x_test, y_test))
