## Copyright (C) 2019, 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Stream sparsity mask based on input corner location. Using tf.roll."""

from typing import Tuple, Dict

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer

from lib.util.tensor import _d_print, debug_build, debug_call, debug_compute

DEBUG = False

class SparseLayer(Layer):
  """Generate mask with square sparse area, at corner from input.

  Init with mask shape side length of square sparse area.
  Expects input of integer tensor specifying top left corner. (row, col)

  ```
  sparse_lay = SparseLayer((32, 32, 3), 7)
  mask_ten = sparse_lay(corner_ten)   # `[None, 2]` -> `[None, 32, 32, 1]`
  ```

  Internals: Uses roll. Times on CPU: roll(2D) 93s, roll(roll()) 95s
  """
  def __init__(self,
               feature_shape: Tuple[int, int, int], # image size: row, col, chan
               occlude_sz: int, # size of the sparse area
               **kwargs):
    """Stores args, makes mask template.

    Arg feature shape is trimmed to one channel, [rows, cols, chan].
    """
    super().__init__(**kwargs)
    self.mask_shape = feature_shape[:2] + (1,)
    self.occlude_sz = occlude_sz
    self.mask = self._make_mask()

  def _make_mask(self) -> tf.Tensor:
    """Returns new mask template, for self feature_shape and occlude_size."""
    mask = np.ones(self.mask_shape, dtype=np.float32)
    mask[:self.occlude_sz, :self.occlude_sz, :] = 0.0
    return tf.constant(mask, dtype=tf.float32, name='mask_tmpl')

  def set_occlude_sz(self, occlude_sz: int) -> None:
    """Set occlude area size."""
    self.occlude_sz = occlude_sz
    self.mask = self._make_mask()

  @debug_build(DEBUG)
  def build(self, input_shape) -> None:
    """Does nothing."""
    super().build(input_shape)

  @tf.function
  def call(self, corner) -> tf.Tensor:
    """Yields mask occluding from corner to + occlude_size."""
    return tf.map_fn(lambda cor: tf.roll(self.mask, shift=cor, axis=(0, 1)),
                     corner, fn_output_signature=tf.float32, name='ones_map')

  @debug_compute(DEBUG)
  def compute_output_shape(self, input_shape) -> Tuple:
    """Ignores input, returns mask shape."""
    return (None,) + self.mask_shape

  def get_config(self) -> Dict:
    """Returns dict of parameters."""
    config = {'feature_shape': self.mask_shape,
              'occlude_sz': self.occlude_sz,}
    base_config = super().get_config()
    return dict(list(base_config.items()) + list(config.items()))
