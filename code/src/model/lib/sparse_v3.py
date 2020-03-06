## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Stream a sparsity mask based on input corner location. Uses tf.gather_nd."""

from typing import Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer

from lib.util.tensor import _d_print, debug_build, debug_call, debug_compute

DEBUG = True

class SparseLayer(Layer):
  """Generate mask with square sparse area, at corner from input.

  Init with mask shape side length of square sparse area.
  Expects input of integer tensor specifying top left corner. (row, col)

  ```
  sparse_lay = SparseLayer((28, 28, 1), 7)
  mask_ten = sparse_lay(corner_ten)   # `[None, 2]` -> `[None, 28, 28, 1]`
  ```

  Internals: Uses gather_nd. Time on CPU: 64s.
  """
  def __init__(self,
               feature_shape: Tuple[int, int, int], # image size: row, col, chan
               occlude_sz: int, # size of the sparse area
               **kwargs):
    super(SparseLayer, self).__init__(**kwargs)

    # Save args
    self.feature_shape = feature_shape  # needed to compute output shape
    self.occlude_sz = occlude_sz  # needed to recreate mask array
    self._make_mask(self.feature_shape)

  def _make_mask(self, feature_shape: Tuple[int, int, int]):
    """Create mask for each sparse location."""
    f_rows, f_cols = feature_shape[:2]
    m_rows, m_cols = (f_rows - self.occlude_sz + 1,
                      f_cols - self.occlude_sz + 1)
    masks = np.ones((m_rows, m_cols) + feature_shape, dtype=np.float32)
    for row in range(m_rows):
      for col in range(m_cols):
        masks[row, col,
              row:row+self.occlude_sz,
              col:col+self.occlude_sz, :] = 0.0
    self.masks = tf.constant(masks, dtype=tf.float32, name='mask')
    self.all_ones = tf.constant(
      np.ones(feature_shape, dtype=np.float32), dtype=tf.float32,
      name='all-ones')

  @debug_build(DEBUG)
  def build(self, input_shape) -> None:
    """Does nothing."""
    super().build(input_shape)

  #@debug_call(DEBUG)
  @tf.function
  def call(self, corners):
    """Yields mask occluding corner + occlude_size."""
    return tf.gather_nd(self.masks, corners)

  @debug_compute(DEBUG)
  def compute_output_shape(self, input_shape):
    # Ignore corner shape, take shape of masks after two index dimentions.
    return (None,) + self.feature_shape

  def get_config(self):
    config = {'feature_shape': self.masks.shape[2:],
              'occlude_sz': self.occlude_sz,}
    base_config = super(SparseLayer, self).get_config()
    return dict(list(base_config.items()) + list(config.items()))
