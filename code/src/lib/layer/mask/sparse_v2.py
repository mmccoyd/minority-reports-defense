## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Layer yields sparsity mask based on input corner location."""

from typing import Tuple, Dict

import numpy as np
import tensorflow as tf
from tensorflow.manip import roll
from tensorflow.keras.layers import Layer

from lib.util.tensor import _d_print, debug_build, debug_call, debug_compute

DEBUG = True

class SparseLayerV2(Layer):
  """Yields mask occluding corner + size.  Init with mask shape.

  # Example
  ```
  sparse_mask = SparseLayer((28, 28, 1), 8)(corner) -> sparse_mask
  ```

  Internals: Uses roll. Another option is tf.gather_nd.
  """
  def __init__(self, feature_shape: Tuple[int, int, int],
               occlude_size: int, #occlude size
               **kwargs):
    """Stores args, makes mask template."""
    super(SparseLayerV2, self).__init__(**kwargs)
    self.feature_shape = feature_shape
    self.occlude_size = occlude_size
    self.mask = self._make_mask()

  def _make_mask(self) -> tf.Tensor:
    """Returns new mask template, for self feature_shape and occlude_size."""
    mask = np.ones(self.feature_shape, dtype=np.float32)
    mask[:self.occlude_size, :self.occlude_size, :] = 0.0
    return tf.constant(mask, dtype=tf.float32, name='mask_tmpl')

  def set_occlude_size(self, occlude_size: int) -> None:
    """Sets occlude area to occlude_size."""
    self.occlude_size = occlude_size
    self.mask = self._make_mask()

  @debug_build(DEBUG)
  def build(self, input_shape) -> None:
    """Does nothing."""
    super(AddPatch, self).build(input_shape)

  @debug_call(DEBUG)
  def call(self, corner) -> tf.Tensor:
    """Yields mask occluding corner + occlude_size."""
    return tf.map_fn(lambda cor: roll(self.mask, shift=cor, axis=(0, 1)),
                     corner, dtype=tf.float32, name='ones_map')

  @debug_compute(DEBUG)
  def compute_output_shape(self, input_shape) -> Tuple:
    """Returns mask shape"""
    return (None,) + self.feature_shape

  def get_config(self) -> Dict:
    """Returns dict of parameters."""
    config = {'feature_shape': self.masks.shape[2:],
              'occlude_size': self.occlude_size,}
    base_config = super(SparseLayerV2, self).get_config()
    return dict(list(base_config.items()) + list(config.items()))
