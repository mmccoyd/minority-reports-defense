## Copyright (C) 2018-2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Stream mask of all ones. One mask per batch. From dummy input."""

from typing import Dict, Tuple, Union

import tensorflow as tf
from tensorflow import debugging
from tensorflow.keras import layers

DEBUG = False

class MaskOnes(layers.Layer):
  """Generate mask with all ones. Per batch output shape '[1, rows, cols, 1]'.

  Init with image shape, less channels, so can use anything as input, like bool.

  Create masks that mask nothing, for use on all_pixel model.

  Example:
      >>> layer = MaskOnes((32, 32))
      >>> layer.compute_output_shape((99))
      TensorShape([None, 32, 32, 1])
      >>> output = layer(range(5))
      >>> output.shape
      TensorShape([1, 32, 32, 1])
      >>> output.numpy().all()
      True
  """
  def __init__(self,
               mask_shape: Union[Tuple[int, int], tf.TensorShape],# without chan
               **kwargs):
    """Create mask with shape `[1, rows, cols, 1]'."""
    # Check inputs
    mask_shape = tf.TensorShape(mask_shape)
    debugging.assert_equal(mask_shape.rank, 2)

    # All ones mask
    self.mask_ones = tf.constant(
      tf.ones((1,) + mask_shape + (1,), dtype=tf.float32), dtype=tf.float32,
      name='mask-ones')
    if DEBUG:
      print(f'MaskOnes: mask shape: {self.mask_ones.shape}')
    super().__init__(**kwargs)

  @tf.function
  def call(self, inputs, **kwargs):
    """Return the all ones mask for each input batch. Ignores inputs, kwargs."""
    del inputs, kwargs # Unused
    return self.mask_ones # seems to broadcast to needed batch size

  def compute_output_shape(self, _input_shape) -> tf.TensorShape:
    """Dimension for batch plus mask shape '[rows, cols, 1]'. Ignore input."""
    del _input_shape
    return (None,) + self.mask_ones.shape[1:]

  def get_config(self) -> Dict:
    config = {'mask_shape': self.mask_ones.shape[1:-1]}
    base_config = super().get_config()
    return dict(list(base_config.items()) + list(config.items()))
