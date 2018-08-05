## Copyright (C) 2018, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Layer creates sparsity grids based on corner locations."""

from typing import Tuple
import numpy as np

import tensorflow as tf
from keras.engine import Layer

from util_tensor import _d_print

DEBUG = True

class SparseLayer(Layer):
  """Generates sparsity mask from input of corner locations.

  Init with shape of mask and size of obscure area.

  # Examples
  ```
    sp_masks = SparseLayer((28, 28, 1), 8)(corner_tl)  -> sparse_masks
  ```
  """
  def __init__(self,
               feature_shape: Tuple[int, int, int],
               obscure: int,
               **kwargs):
    super(SparseLayer, self).__init__(**kwargs)

    # A mask for each obscure location
    f_rows, f_cols = feature_shape[:2]
    m_rows, m_cols = f_rows - obscure + 1, f_cols - obscure + 1
    masks = np.ones((m_rows, m_cols) + feature_shape, dtype=np.float32)
    for row in range(m_rows):
      for col in range(m_cols):
        masks[row, col, row:row+obscure, col:col+obscure, :] = 0.0
    self.masks = tf.constant(masks, dtype=tf.float32, name='mask')

    self.feature_shape = feature_shape  # for compute output shape
    self.obscure = obscure  # needed to recreate mask array

  def build(self, input_shape):
    if DEBUG:
      print('SparseLayer build input_shape', input_shape)
    assert input_shape == (None, 2), input_shape

  def call(self, inputs):
    if DEBUG:
      _d_print(inputs, 'SparseLayer call inputs')

    def fun(corner):
      """Return image mask at corner."""
      _d_print(corner, 'SparseLayer call fun inputs')
      row, col = corner[0], corner[1]  # which are Tensors...
      return self.masks[row, col]

    # Sparse map for each input corner
    sparsity = tf.map_fn(fun, inputs, dtype=tf.float32, name='sparsity')
    if DEBUG:
      _d_print(sparsity, 'layer_sparse out internal')
    return sparsity

  def compute_output_shape(self, input_shape):
    # Ignore corner shape, take shape of masks after two index dimentions.
    res = (None,) + self.feature_shape
    if DEBUG:
      print('layer_sparse compute_output_shape  shape:', res, flush=True)
    return res

  def get_config(self):
    config = {'feature_shape': self.masks.shape[2:],
              'obscure': self.obscure,}
    base_config = super(SparseLayer, self).get_config()
    return dict(list(base_config.items()) + list(config.items()))
