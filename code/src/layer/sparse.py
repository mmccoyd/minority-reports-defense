## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Layer returns sparsity grids based on input corner locations."""

from typing import Tuple

import numpy as np
import tensorflow as tf
from keras.engine import Layer

from util.tensor import _d_print, debug_build, debug_call, debug_compute

DEBUG = True

class SparseLayer(Layer):
  """Generate mask with sparse area at corner from input tensor.

  Init with mask shape and square sparse area size.

  # Examples
  ```
    sp_masks = SparseLayer((28, 28, 1), 8)(corner_tl)  -> sparse_masks
  ```

  With size = 0, create masks that mask nothing, for use on all_pixel model.
  """
  def __init__(self,
               feature_shape: Tuple[int, int, int], # image size
               size: int, # size of the sparse area
               **kwargs):
    super(SparseLayer, self).__init__(**kwargs)

    # Save args
    self.feature_shape = feature_shape  # needed to compute output shape
    self.size = size  # needed to recreate mask array

  def _make_mask(self, feature_shape: Tuple[int, int, int]):
    """Create mask for each sparse location."""
    f_rows, f_cols = feature_shape[:2]
    m_rows, m_cols = f_rows - self.size + 1, f_cols - self.size + 1
    masks = np.ones((m_rows, m_cols) + feature_shape, dtype=np.float32)
    for row in range(m_rows):
      for col in range(m_cols):
        masks[row, col, row:row+self.size, col:col+self.size, :] = 0.0
    self.masks = tf.constant(masks, dtype=tf.float32, name='mask')

  @debug_build(DEBUG)
  def build(self, input_shape) -> None:
    assert input_shape == (None, 2), input_shape # input is the corner coords
    self._make_mask(self.feature_shape)

  @debug_call(DEBUG)
  def call(self, corners):

    def fun(corner):
      """Return image mask at corner."""
      _d_print(corner, 'SparseLayer call fun inputs')
      row, col = corner[0], corner[1]  # which are Tensors...
      return self.masks[row, col]

    # Sparse map for each input corner
    return tf.map_fn(fun, corners, dtype=tf.float32, name='sparsity')

  @debug_compute(DEBUG)
  def compute_output_shape(self, input_shape):
    # Ignore corner shape, take shape of masks after two index dimentions.
    return (None,) + self.feature_shape

  def get_config(self):
    config = {'feature_shape': self.masks.shape[2:],
              'size': self.size,}
    base_config = super(SparseLayer, self).get_config()
    return dict(list(base_config.items()) + list(config.items()))
