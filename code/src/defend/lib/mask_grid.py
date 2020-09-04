## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Stream strided masks to occlude any patch nine times."""

from typing import Tuple, Dict, Union

import tensorflow as tf
from tensorflow.keras import layers

from defend.lib import coords_grid, mask_sparse, util

DEBUG = False

class MaskGrid(layers.Layer):
  """Stream masks for all needed occludes. (Private implementation baseclass.)
  """

  @tf.function
  def call(self, inputs, **kwargs) -> tf.Tensor:
    """Stream one set of masks for each batch. Ignores kwargs. Input is dummy.
    """
    del kwargs # Unused
    inputs = tf.convert_to_tensor(inputs)

    ten_coords = self.lay_coords(inputs)
    ten_masks = self.lay_masks(ten_coords)
    return ten_masks

  def get_config(self) -> Dict:
    config = {'feature_shape': self.lay_masks.mask_shape,
              'patch': self.lay_coords.patch,
              'stride': self.lay_coords.stride}
    base_config = super().get_config()
    return dict(list(base_config.items()) + list(config.items()))


class MaskGrid1D(MaskGrid):
  """Stream masks for 1D image. For testing.

  Example:
    >>> image=15; patch=3; stride=2
    >>> layer = MaskGrid1D((image, 3), patch, stride)
    >>> layer([1, 2, 3, 4]).shape
    TensorShape([9, 15, 1])

    >>> tensor = layer([1])
    >>> tensor.shape, tensor.dtype
    (TensorShape([9, 15, 1]), tf.float32)

    >>> tf.cast(tf.squeeze(tensor), tf.uint8)
    <tf.Tensor: shape=(9, 15), dtype=uint8, numpy=
    array([[0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
           [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
           [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
           [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
           [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1],
           [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
           [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
           [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
           [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]], dtype=uint8)>
  """

  def __init__(self,
               feature_shape: Union[Tuple[int, int], tf.TensorShape],# col, chan
               patch: int,
               stride: int, # of the zeroed areas
               **kwargs):
    super().__init__(**kwargs)
    feature_shape = tf.TensorShape(feature_shape)
    self.lay_coords = coords_grid.CoordsGrid1D(feature_shape[:-1],
                                               patch,
                                               stride)
    occlude = util.occlude_size(patch, stride)
    self.lay_masks = mask_sparse.MaskSparse1D(feature_shape,
                                              occlude)


class MaskGrid2D(MaskGrid):
  """Stream masks for all needed occludes for 2D image.

  Example:
    >>> feature_shape= [5, 5, 3]; patch=2; stride=1
    >>> layer = MaskGrid2D(feature_shape, patch, stride)
    >>> tensor = layer([1])
    >>> tensor.shape, tensor.dtype,
    (TensorShape([36, 5, 5, 1]), tf.float32)

    >>> tf.cast(tf.squeeze(tensor[:7]), tf.uint8) #doctest:+NORMALIZE_WHITESPACE
    <tf.Tensor: shape=(7, 5, 5), dtype=uint8, numpy=
    array([[[0, 0, 1, 1, 1],
            [0, 0, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1]],
           [[0, 0, 0, 1, 1],
            [0, 0, 0, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1]],
           [[0, 0, 0, 0, 1],
            [0, 0, 0, 0, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1]],
           [[1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1]],
           [[1, 1, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1]],
           [[1, 1, 1, 0, 0],
            [1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1]],
           [[0, 0, 1, 1, 1],
            [0, 0, 1, 1, 1],
            [0, 0, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1]]], dtype=uint8)>
  """

  def __init__(self,
               feature_shape: Union[Tuple[int, int, int], tf.TensorShape],#r,c,c
               patch: int,
               stride: int, # of the zeroed areas
               **kwargs):
    super().__init__(**kwargs)
    feature_shape = tf.TensorShape(feature_shape)
    self.lay_coords = coords_grid.CoordsGrid2D(feature_shape[:-1],
                                               patch,
                                               stride)
    occlude = util.occlude_size(patch, stride)
    self.lay_masks = mask_sparse.MaskSparse2D(feature_shape,
                                              occlude)
