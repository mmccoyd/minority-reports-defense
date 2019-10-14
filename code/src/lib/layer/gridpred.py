## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Layer creates prediction grid for images its given."""

from typing import Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer

from lib.util.tensor import _d_print, debug_build, debug_call, debug_compute

DEBUG = True

class GridPredLayer(Layer):
  """Create prediction grid for images given.

  Conceptually easier to think of creating full grid for each image separately.

  Interally obscures each possible location in turn to get prediction from CNN.


  # Parameters
  - image size
  - obscure size

  # Init
  Creates own array of sparsity masks.

  # Input, to call()
  - Images, unmodified by any obscure effort.

  # Call
  row range
    col range
      get sparsity mask
      pred = cnn([image(s), sparsity])
      splice col preds
    splice row pred

  # Output, of call()
  - grid of softmax predictions for each image


  # Examples
  ```
    sp_masks = SparseLayer((28, 28, 1), 8)(corner_tl)  -> sparse_masks
  ```
  """
  def __init__(self,
               obscure: int,
               **kwargs):
    super(GridPredLayer, self).__init__(**kwargs)

    # Save args
    self.obscure = obscure  # needed to recreate mask array

  def _make_mask(self, feature_shape: Tuple[int, int, int]):
    """Create mask for each obscure location."""
    f_rows, f_cols = feature_shape[:2]
    m_rows, m_cols = f_rows - self.obscure + 1, f_cols - self.obscure + 1
    masks = np.ones((m_rows, m_cols) + feature_shape, dtype=np.float32)
    for row in range(m_rows):
      for col in range(m_cols):
        masks[row, col, row:row+self.obscure, col:col+self.obscure, :] = 0.0
    self.masks = tf.constant(masks, dtype=tf.float32, name='mask')

  @debug_build(DEBUG)
  def build(self, input_shape) -> None:
    assert len(input_shape) == 4, input_shape
    self._make_mask(input_shape[1:])
    super(GridPredLayer, self).build(input_shape)

  @debug_call(DEBUG)
  def call(self, images):
    size = images.shape[1]
    def fun(corner):
      """Return image mask at corner."""
      _d_print(corner, 'SparseLayer call fun inputs')
      row, col = corner[0], corner[1]  # which are Tensors...
      return self.masks[row, col]

    # Sparse map for each input corner
    #tf.map_fn(fun, corner, dtype=tf.float32, name='sparsity')

    begin = [0, 0, 0, 0]
    size = [-1, size - self.obscure + 1, size - self.obscure + 1, 1]
    return tf.slice(images, begin, size, name='fake_pred')

  @debug_compute(DEBUG)
  def compute_output_shape(self, input_shape):
    # Ignore corner shape, take shape of masks after two index dimentions.
    size = input_shape[1]
    return (None,) + (size - self.obscure + 1,
                      size - self.obscure + 1, 1)

  def get_config(self):
    config = {'obscure': self.obscure,}
    base_config = super(SparseLayer, self).get_config()
    return dict(list(base_config.items()) + list(config.items()))
