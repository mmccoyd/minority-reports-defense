## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Stream a sparsity mask based on input corner location. Uses tf.gather_nd."""

from typing import Dict, Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer

from lib.util.tensor import debug_build, debug_compute

DEBUG = True

class SparseLayer(Layer):
  """Generate mask with square sparse area, at corner from input.

  Note: Replaced by mask_sparse which uses tf.roll to be more space efficient.

  Init with mask shape side length of square sparse area.
  Expects input of integer tensor specifying top left corner. (row, col)

  ```
  sparse_lay = SparseLayer((32, 32, 3), 7)
  mask_ten = sparse_lay(corner_ten)   # `[None, 2]` -> `[None, 32, 32, 1]`
  ```

  Internals: Uses gather_nd. Time on CPU: 64s.
  """
  def __init__(self,
               feature_shape: Tuple[int, int, int], # image size: row, col, chan
               occlude_sz: int, # size of the sparse area
               **kwargs):
    """Arg feature shape is trimmed to one channel, [rows, cols, chan]. """
    super().__init__(**kwargs)

    # Save args
    self.mask_shape = feature_shape[:2] + (1,) # needed to compute output shape
    self.occlude_sz = occlude_sz  # needed to recreate mask array
    self._make_mask(self.mask_shape)
    if DEBUG:
      print(f'SparseLayer init: mask: {self.masks.shape},'
            f' ones: {self.all_ones.shape}, occlude: {self.occlude_sz}')

  def _make_mask(self, mask_shape: Tuple[int, int, int]):
    """Create mask for each sparse location."""
    f_rows, f_cols = mask_shape[:2]
    m_rows, m_cols = (f_rows - self.occlude_sz + 1,
                      f_cols - self.occlude_sz + 1)
    masks = np.ones((m_rows, m_cols) + mask_shape, dtype=np.float32)
    for row in range(m_rows):
      for col in range(m_cols):
        masks[row, col,
              row:row+self.occlude_sz,
              col:col+self.occlude_sz, :] = 0.0
    self.masks = tf.constant(masks, dtype=tf.float32, name='mask')
    self.all_ones = tf.constant(
      np.ones(mask_shape, dtype=np.float32), dtype=tf.float32,
      name='all-ones')

  @debug_build(DEBUG)
  def build(self, input_shape) -> None:
    """Does nothing."""
    super().build(input_shape)

  @tf.function
  def call(self, inputs, **kwargs) -> tf.Tensor:
    """Yield masks occluding from corner to + occlude_size. Ignore kwargs."""
    del kwargs # Unused
    return tf.gather_nd(self.masks, inputs)

  @debug_compute(DEBUG)
  def compute_output_shape(self, input_shape) -> Tuple:
    """Ignores input, returns mask shape."""
    return (None,) + self.mask_shape

  def get_config(self) -> Dict:
    config = {'feature_shape': self.mask_shape,
              'occlude_sz': self.occlude_sz,}
    base_config = super().get_config()
    return dict(list(base_config.items()) + list(config.items()))
