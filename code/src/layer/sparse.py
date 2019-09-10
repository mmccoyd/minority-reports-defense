## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Layer returns a sparsity grid based on input corner location."""

from typing import Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer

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
               sess: tf.Session,
               feature_shape: Tuple[int, int, int], # image size
               size: int, # size of the sparse area
               **kwargs):
    super(SparseLayer, self).__init__(**kwargs)

    # Save args
    self.sess = sess  # to update variable
    self.feature_shape = feature_shape  # needed to compute output shape
    self.size = size  # needed to recreate mask array

    # Variable for use mask
    self.var_use_mask = tf.contrib.eager.Variable(True) # bool

    # Placeholder to update variable
    self.assign_use_mask = tf.placeholder(np.bool, shape=())

  def _make_mask(self, feature_shape: Tuple[int, int, int]):
    """Create mask for each sparse location."""
    f_rows, f_cols = feature_shape[:2]
    m_rows, m_cols = f_rows - self.size + 1, f_cols - self.size + 1
    masks = np.ones((m_rows, m_cols) + feature_shape, dtype=np.float32)
    for row in range(m_rows):
      for col in range(m_cols):
        masks[row, col, row:row+self.size, col:col+self.size, :] = 0.0
    self.masks = tf.constant(masks, dtype=tf.float32, name='mask')
    self.all_ones = tf.constant(
      np.ones(feature_shape, dtype=np.float32), dtype=tf.float32,
      name='all-ones')

  @debug_build(DEBUG)
  def build(self, input_shape) -> None:
    assert input_shape == (None, 2), input_shape # input is the corner coords
    self._make_mask(self.feature_shape)
    super(SparseLayer, self).build(input_shape)

  def use_mask(self, use_mask: bool):
    """Set if to use a mask."""
    self.sess.run(tf.assign(self.var_use_mask, self.assign_use_mask),
                  {self.assign_use_mask: use_mask,})

  @debug_call(DEBUG)
  def call(self, corners):

    def fun(corner):
      """Return image mask at corner, or all-ones map if map not used."""
      _d_print(corner, 'SparseLayer call fun inputs')
      return tf.cond(
        self.var_use_mask,
        lambda: self.masks[corner[0], corner[1]],
        lambda: self.all_ones)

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
