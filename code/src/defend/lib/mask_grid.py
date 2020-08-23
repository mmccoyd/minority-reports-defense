## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Stream grid of strided masks to occlude patch."""

from typing import Tuple, Dict, Union

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

from defend.lib import coords_grid, mask_sparse
from lib.util.tensor import _d_print, debug_build, debug_call, debug_compute

DEBUG = False

class MaskGrid1D(layers.Layer):
  """

  Example:
    >>> image=15; patch=3; stride=2
    >>> layer = MaskGrid1D((image, 3), patch, stride)
    >>> tensor = layer([1])
    >>> tensor.dtype
    tf.float32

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
    self.lay_masks = mask_sparse.MaskSparse1D(feature_shape,
                                              self.lay_coords.occlude)


  @tf.function
  def call(self, inputs) -> tf.Tensor:
    inputs = tf.convert_to_tensor(inputs)

    ten_coords = self.lay_coords(inputs)
    ten_masks = self.lay_masks(ten_coords)
    return ten_masks

  def get_config(self) -> Dict:
    config = {'feature_shape': self.lay_masks.feature_shape,
              'patch': self.lay_coords.patch,
              'stride': self.lay_coords.stride}
    base_config = super(MaskOnes, self).get_config()
    return dict(list(base_config.items()) + list(config.items()))
