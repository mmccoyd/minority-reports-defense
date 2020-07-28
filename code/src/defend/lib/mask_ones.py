## Copyright (C) 2018, 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Stream mask of all ones. From dummy input."""

from typing import Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

from lib.util.tensor import _d_print, debug_build, debug_call, debug_compute

DEBUG = False

class MaskOnes(layers.Layer):
  """Generate mask with all ones. Shape is (rows, cols, 1).

  Init with image shape, less channels, so can use anything as input, like bool.

  # Example
  ```
    one_mask = MaskOnes((32, 32)))(fake_tensor_in) -> ones_mask  (32, 32, 1)
  ```

  Create masks that mask nothing, for use on all_pixel model.
  """
  def __init__(self,
               mask_shape: Tuple[int, int], # image size
               **kwargs):
    """Save feature shape."""
    super().__init__(**kwargs)
    self.mask_shape = mask_shape + (1,)  # needed to compute output shape
    assert len(self.mask_shape) == 3, self.mask_shape

  @debug_build(DEBUG)
  def build(self, input_shape) -> None:
    """Create all ones mask."""
    self.mask_ones = tf.constant(
      np.ones((1,) + self.mask_shape, dtype=np.float32), dtype=tf.float32,
      name='mask-ones')
    if DEBUG:
      print(f'MaskOnes: mask shape: {self.mask_ones.shape}')
    super().build(input_shape)

  #@debug_call(DEBUG)
  @tf.function
  def call(self, dummy_input):
    """Produce an all ones mask for each input."""
    return self.mask_ones # seems to broadcast to needed batch size

  @debug_compute(DEBUG)
  def compute_output_shape(self, input_shape):
    # Ignore corner shape, take shape of masks after two index dimentions.
    return (None,) + self.mask_shape

  def get_config(self):
    config = {'mask_shape': self.mask_shape[:-1]}
    base_config = super(MaskOnes, self).get_config()
    return dict(list(base_config.items()) + list(config.items()))
