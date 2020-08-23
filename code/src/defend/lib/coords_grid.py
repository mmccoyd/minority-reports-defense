## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Streams occude coordinates to cover each strided occlude needed."""

from typing import Tuple, Dict, Union

import numpy as np
import tensorflow as tf
from tensorflow import debugging
from tensorflow.keras import layers

from lib.util.tensor import _d_print, debug_build, debug_call, debug_compute

DEBUG = False

class CoordsGrid(layers.Layer):
  """Stream strided start coordinates for occlusions to cover image.

  For 2D grid, coord is the top left corner of the occlude.
  For 1D testing, coord is the left of the occlude.

  Example:
    32 x 32 image, stride 2, occlude 11   (for a 5x5 patch + 2*3)
    >>> layer = CoordsGrid((32, 32), 2, 11)
  """

  def __init__(self,
               feature_shape: Union[Tuple[int, int], tf.TensorShape],
               stride: int,
               occlude: int,
               **kwargs):
    super().__init__(**kwargs)
    self.feature_shape = tf.TensorShape(feature_shape[:-1])
    self.stride = stride
    self.occlude = occlude

    rows, cols = feature_shape
    #print(rows, cols)

    self.start = -(2 * stride)
    self.end = (rows - occlude + 1) + 2 * stride   # occlude was patch

  def call(self, dummy) -> tf.Tensor:
    rows = tf.range(self.start, self.end, self.stride)
    cols = tf.range(self.start, self.end, self.stride)

    #print(rows * cols)

    grid  =  tf.stack(tf.meshgrid(rows, cols), axis=-1)

    return grid


  def get_config(self) -> Dict:
    """Returns dict of parameters."""
    config = {'feature_shape': self.feature_shape,
              'patch': self.patch,
              'stride': self.stride,
    }
    base_config = super().get_config()
    return dict(list(base_config.items()) + list(config.items()))

  def __repr__(self):
    return (super().__repr__() + '\n' +
            self.__class__.__qualname__ + '\n'
            f'  Feature shape: {self.feature_shape}'
            '    {type(self.feature_shape)}\n'
            f'  Patch: {self.patch}     {type(self.patch)}\n'
            f'  Stride: {self.stride}      {type(self.stride)}\n'
            f'  Start: {self.start}   {type(self.start)}\n'
            f'  End: {self.end}   {type(self.end)}\n'
    )


class CoordsGrid1D(layers.Layer):
  """Stream for 1D image. For testing.

  Example:
    >>> cols=15; patch=3; stride=2
    >>> layer = CoordsGrid1D([cols], patch, stride)
    >>> layer.occlude
    8

    >>> layer(range(3))     #doctest: +NORMALIZE_WHITESPACE
    <tf.Tensor: shape=(9,), dtype=int32,
    numpy=array([-4, -2,  0,  2,  4,  6,  8, 10, 12], dtype=int32)>
  """
  def __init__(self,
               feature_shape: Union[Tuple[int], tf.TensorShape],#cols, no chan
               patch: int,
               stride: int,
               **kwargs):
    """
    Args:
    - feature_shape: [cols] of features.

    To cover patch, occlude size will be created as:
    - stride == 1: occlude = patch + 2 * stride
    - stride >= 2: occlude = patch + 3 * stride - 1
    """
    debugging.assert_greater_equal(feature_shape[0], 1)
    debugging.assert_greater_equal(patch, 1)
    debugging.assert_greater_equal(stride, 1)

    super().__init__(**kwargs)

    # Save inputs
    self.feature_shape = tf.TensorShape(feature_shape)
    self.patch = patch
    self.stride = stride

    # Occlude to ensure coverage mid image
    if stride == 1:
      occlude = patch + 2
    else:
      occlude = patch + 3 * stride - 1

    self.occlude = occlude

    cols = feature_shape[0]

    # Cover left-most patch by stride two left, as 0 covers and -two as well
    self.start = -(2 * stride)

    # Cover right-most patch by ...?
    self.end = (cols - patch + 1)

  @tf.function
  def call(self, inputs) -> tf.Tensor:
    """Ignores inputs. Returns one set of coords per batch."""
    del inputs
    cols = tf.range(self.start, self.end, self.stride)
    return cols

  def get_config(self) -> Dict:
    config = {'feature_shape': self.feature_shape,
              'patch': self.patch,
              'stride': self.stride}
    base_config = super(MaskOnes, self).get_config()
    return dict(list(base_config.items()) + list(config.items()))
