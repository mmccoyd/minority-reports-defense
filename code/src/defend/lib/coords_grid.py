## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Stream occlude coordinates to create occludes needed. Dummy input."""

from typing import Tuple, Dict, Union

import tensorflow as tf
from tensorflow import debugging
from tensorflow.keras import layers

class CoordsGrid(layers.Layer):
  """Stream strided start coordinates for occlusions to cover image.

  (private, used as implementation base)
  """
  def __init__(self,
               feature_shape: Union[Tuple[int], tf.TensorShape],
               patch: int,
               stride: int,
               **kwargs):
    """Check inputs,

    Args:
    - feature_shape: [cols] or [rows, cols] of features.
    - patch: attack patch size
    - stride: pixels we will stride occlude by across the image
    """
    debugging.assert_greater_equal(feature_shape[0], 1)
    debugging.assert_greater_equal(patch, 1)
    debugging.assert_greater_equal(stride, 1)
    super().__init__(**kwargs)

    # Save inputs: shape, patch, stride
    self.feature_shape = tf.TensorShape(feature_shape)  # for config
    self.patch = patch  # for config
    self.stride = stride  # for call

    # Start and end needed for call
    # Cover left-most patch by stride two left, as 0 covers and -two as well
    # Cover right-most patch by ...?
    feature_side = feature_shape[0]
    self.start = -(2 * stride)
    self.end = (feature_side - patch + 1)

  def compute_output_shape(self, input_shape):
    """Output is (rows*cols, 2). Ignores input shape."""
    del input_shape
    return self.grid_coords.shape

  def get_config(self) -> Dict:
    config = {'feature_shape': self.feature_shape,
              'patch': self.patch,
              'stride': self.stride}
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
            f'  Output shape: {self.compute_output_shape(0)}\n'
            f'  Grid shape: {self.grid_shape}   {type(self.grid_shape)}\n'
    )

class CoordsGrid1D(CoordsGrid):
  """Stream for 1D image. For testing. Coord is the left of the occlude.

  Example:
    >>> feature_shape=[15]; patch=3; stride=2
    >>> layer = CoordsGrid1D(feature_shape, patch, stride)
    >>> layer.grid_shape, layer.start, layer.end
    (TensorShape([9]), -4, 13)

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
    - patch: attack patch size
    - stride: pixels we will stride occlude by across the image

    """
    super().__init__(feature_shape, patch, stride, **kwargs)
    self.grid_coords = tf.range(self.start, self.end, self.stride)
    self.grid_shape = tf.TensorShape([self.grid_coords.shape[0]])

  @tf.function
  def call(self, inputs, **kwargs) -> tf.Tensor:
    """Returns one set of coords per batch. Ignore inputs and keywords."""
    del inputs, kwargs
    return self.grid_coords

class CoordsGrid2D(CoordsGrid):
  """Stream top-left coordinates for occludes to stride across 2D image.

  Feature_shape must be square. rows == cols. For subclass simplicity.

  Example:
    >>> feature_shape = [5, 5]
    >>> patch = 2
    >>> stride = 1  # meaning occlude would be 4
    >>> layer = CoordsGrid2D(feature_shape, patch, stride)
    >>> layer.grid_shape, layer.start, layer.end
    (TensorShape([6, 6]), -2, 4)

    >>> layer(range(3))     #doctest: +NORMALIZE_WHITESPACE
    <tf.Tensor: shape=(36, 2), dtype=int32, numpy=
    array([[-2, -2], [-2, -1], [-2,  0], [-2,  1], [-2,  2], [-2,  3],
           [-1, -2], [-1, -1], [-1,  0], [-1,  1], [-1,  2], [-1,  3],
           [ 0, -2], [ 0, -1], [ 0,  0], [ 0,  1], [ 0,  2], [ 0,  3],
           [ 1, -2], [ 1, -1], [ 1,  0], [ 1,  1], [ 1,  2], [ 1,  3],
           [ 2, -2], [ 2, -1], [ 2,  0], [ 2,  1], [ 2,  2], [ 2,  3],
           [ 3, -2], [ 3, -1], [ 3,  0], [ 3,  1], [ 3,  2], [ 3,  3]],
           dtype=int32)>
  """
  def __init__(self,
               feature_shape: Union[Tuple[int], tf.TensorShape],#row,col,no chan
               patch: int,
               stride: int,
               **kwargs):
    """Create list of coordinates pairs to create grid.

    Args:
    - feature_shape: [rows, cols] of features.
    - patch: attack patch size
    - stride: pixels we will stride occlude by across the image
    """
    debugging.assert_greater_equal(feature_shape[1], 1)
    debugging.assert_equal(feature_shape[0], feature_shape[1])
    super().__init__(feature_shape, patch, stride, **kwargs)
    rows = tf.range(self.start, self.end, self.stride)
    cols = tf.range(self.start, self.end, self.stride)
    self.grid_coords = tf.reshape(tf.stack(tf.meshgrid(rows, cols,
                                                       indexing='ij'),
                                           axis=-1), [-1, 2])
    self.grid_shape = tf.TensorShape([rows.shape[0], cols.shape[0]])

  @tf.function
  def call(self, inputs, **kwargs) -> tf.Tensor:
    """Return one set of coords per batch. Ignore inputs and keywords."""
    del inputs, kwargs
    return self.grid_coords
