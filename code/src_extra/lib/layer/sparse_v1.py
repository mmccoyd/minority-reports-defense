## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Stream a sparsity mask based on input corner location. Uses map_fn, array."""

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

  With size = 0, create masks that mask nothing, for use on all_pixel model.

  ```
  sparse_lay = SparseLayer((32, 32, 3), 7)
  mask_ten = sparse_lay(corner_ten)   # `[None, 2]` -> `[None, 32, 32, 1]`
  ```

  Internal:  Picks from array in map_fn. Times on CPU 107s.
  """
  def __init__(self,
               #sess: tf.Session,
               feature_shape: Tuple[int, int, int], # image size: row, col, chan
               occlude_sz: int, # size of the sparse area
               **kwargs):
    """Arg feature shape is trimmed to one channel, [rows, cols, chan]. """
    super(SparseLayer, self).__init__(**kwargs)

    # Save args
    #self.sess = sess  # to update variable
    self.mask_shape = feature_shape[:2] + (1,) # needed to compute output shape
    self.occlude_sz = occlude_sz  # needed to recreate mask array
    self._make_mask(self.mask_shape)
    if DEBUG:
      print(f'SparseLayer init: mask: {self.masks.shape},'
            f' ones: {self.all_ones.shape}')

    # Variable for use mask
    #self.var_use_mask = tf.contrib.eager.Variable(True) # bool

    # Placeholder to update variable
    #self.assign_use_mask = tf.placeholder(np.bool, shape=())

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

  #def use_mask(self, use_mask: bool):
  #  """Set if to use a mask."""
  #  self.sess.run(tf.assign(self.var_use_mask, self.assign_use_mask),
  #                {self.assign_use_mask: use_mask,})

  #@debug_call(DEBUG)
  @tf.function
  def call(self, corners):
    """Yields mask occluding from corner to + occlude_size."""

    #def fun(corner):
    #  """Return image mask at corner, or all-ones map if map not used."""
    #  _d_print(corner, 'SparseLayer call fun inputs')
    #  return tf.cond(
    #    self.var_use_mask,
    #    lambda: self.masks[corner[0], corner[1]],
    #    lambda: self.all_ones)

    # Sparse map for each input corner
    return tf.map_fn(
      lambda corner: self.masks[corner[0], corner[1]],
      corners, dtype=tf.float32, name='sparsity')

  @debug_compute(DEBUG)
  def compute_output_shape(self, input_shape):
    # Ignore corner shape, take shape of masks after two index dimentions.
    return (None,) + self.mask_shape

  def get_config(self):
    config = {'feature_shape': self.mask_shape,
              'occlude_sz': self.occlude_sz,}
    base_config = super(SparseLayer, self).get_config()
    return dict(list(base_config.items()) + list(config.items()))
