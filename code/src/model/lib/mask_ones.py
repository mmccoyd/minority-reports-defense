## Copyright (C) 2018, 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Stream mask of all ones. From dummy input."""

from typing import Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer

from lib.util.tensor import _d_print, debug_build, debug_call, debug_compute

DEBUG = False

class MaskOnes(Layer):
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
    super(MaskOnes, self).__init__(**kwargs)
    self.mask_shape = mask_shape + (1,)  # needed to compute output shape
    assert len(self.mask_shape) == 3, self.mask_shape

  @debug_build(DEBUG)
  def build(self, input_shape) -> None:
    """Create all ones mask."""
    self.all_ones = tf.constant(
      np.ones(self.mask_shape, dtype=np.float32), dtype=tf.float32,
      name='all-ones')
    super(MaskOnes, self).build(input_shape)

  #@debug_call(DEBUG)
  @tf.function
  def call(self, fake):
    """Produce an all ones mask for each input."""
    def fun(corner):
      """Return image mask at corner, or all-ones map if map not used."""
      #_d_print(corner, 'MaskOnes call fun inputs')
      return self.all_ones

    # All ones map for each (fake) input
    return tf.map_fn(fun, fake, dtype=tf.float32, name='ones_map')

  @debug_compute(DEBUG)
  def compute_output_shape(self, input_shape):
    # Ignore corner shape, take shape of masks after two index dimentions.
    return (None,) + self.mask_shape

  def get_config(self):
    config = {'mask_shape': self.masks.shape[2:],}
    base_config = super(MaskOnes, self).get_config()
    return dict(list(base_config.items()) + list(config.items()))
