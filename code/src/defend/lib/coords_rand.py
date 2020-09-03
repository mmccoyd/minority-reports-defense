## Copyright (C) 2018, 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Stream random coordinate pairs. From dummy input."""

import tensorflow as tf
from tensorflow.keras import layers

from lib.util.tensor import debug_build, debug_compute

DEBUG = False

class CoordsRand(layers.Layer):
  """Create random 2D coordinates, ([0..size-1], [0..size-1]), from dummy input.

  Example:
    >>> layer = CoordsRand(21)
    >>> coords = layer(tf.convert_to_tensor([0, 0, 0, 0]))
    >>> coords.shape; 0 <= coords.numpy().min(); coords.numpy().max() < 21
    TensorShape([4, 2])
    True
    True
  """
  def __init__(self,
               size: int,
               **kwargs):
    """Save size.

    Args:
    - size: returned coordinates are [0...size-1]
    """
    assert isinstance(size, int)
    super().__init__(**kwargs)

    self.size = size
    if DEBUG:
      print(f'Coords __init__(). Input size {size} of type {type(size)}')

  @debug_build(DEBUG)
  def build(self, input_shape):
    """Ignore input shape.""" # We have just to add debugging
    super().build(input_shape)

  @tf.function
  def call(self, inputs, **kwargs):
    """Coords for each item in input batch. Ignores kwargs."""
    del kwargs
    return tf.map_fn(
      lambda _dummy: tf.random.uniform([2], maxval=self.size, dtype=tf.int32),
      inputs, fn_output_signature=tf.int32, name='coords')

  @debug_compute(DEBUG)
  def compute_output_shape(self, input_shape):
    """Output shape should be tensor of (row, col). Ignore input shape."""
    del input_shape # Unused
    return (None, 2)

  def get_config(self):
    config = super().get_config()
    config.update({'size': self.size})
    return config
