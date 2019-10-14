## Copyright (C) 2018, 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Stream masks of all ones. From dummy input."""

from typing import Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer

from lib.util.tensor import _d_print, debug_build, debug_call, debug_compute

DEBUG = False

class MaskOnes(Layer):
  """Generate mask with all ones.

  Init with mask shape so that we can use anything, such as true, as input.

  # Example
  ```
    ones_mask = MaskOnes((28, 28, 1))(fake_tensor_in)  -> ones_mask
  ```

  Create masks that mask nothing, for use on all_pixel model.
  """
  def __init__(self,
               feature_shape: Tuple[int, int, int], # image size
               **kwargs):
    """Save feature shape."""
    super(MaskOnes, self).__init__(**kwargs)
    self.feature_shape = feature_shape  # needed to compute output shape

  @debug_build(DEBUG)
  def build(self, input_shape) -> None:
    """Create all ones mask."""
    self.all_ones = tf.constant(
      np.ones(self.feature_shape, dtype=np.float32), dtype=tf.float32,
      name='all-ones')
    super(MaskOnes, self).build(input_shape)

  @debug_call(DEBUG)
  def call(self, fake):

    def fun(corner):
      """Return image mask at corner, or all-ones map if map not used."""
      #_d_print(corner, 'MaskOnes call fun inputs')
      return self.all_ones

    # All ones map for each (fake) input
    return tf.map_fn(fun, fake, dtype=tf.float32, name='ones_map')

  @debug_compute(DEBUG)
  def compute_output_shape(self, input_shape):
    # Ignore corner shape, take shape of masks after two index dimentions.
    return (None,) + self.feature_shape

  def get_config(self):
    config = {'feature_shape': self.masks.shape[2:],}
    base_config = super(MaskOnes, self).get_config()
    return dict(list(base_config.items()) + list(config.items()))
