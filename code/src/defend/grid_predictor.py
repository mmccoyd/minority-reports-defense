## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Prediction functions on image tensors."""

import sys
from typing import Tuple

import numpy as np
import tensorflow as tf

from . import lib

DEBUG = True

class OccludeGridPredictor(object):
  """Return float16 softmax prediction grid."""
  # pylint: disable=too-many-arguments
  # TODO move into DefenderModel with new mask creation layers.

  def __init__(self,
               model,
               feature_shape: Tuple[int, int, int],
               patch_sz: int,
               stride: int,
               num_labels):
    """Create array of masks (image_rows, image_cols, 1)."""
    self.model = model

    # Coords for grid
    self.lay_coords = lib.CoordsGrid2D(feature_shape[:-1], patch_sz, stride)
    self.num_results = self.lay_coords.compute_output_shape(0)[0]
    self.grid_shape = self.lay_coords.grid_shape
    self.batch = self.grid_shape[0]
    self.ten_coords = tf.reshape(self.lay_coords(0)[tf.newaxis],
                                 (-1, self.batch, 2))

    # Layer for batch of masks
    occlude = lib.occlude_size(patch_sz, stride)
    self.lay_mask = lib.MaskSparse2D(feature_shape, occlude)

    # To reshape predictons to grid
    self.num_labels = num_labels

  @tf.function
  def predict(self, image):
    """Predict for one image.

    args:
    - image - batch of one image (1, img_rows, img_cols, channels)

    Returns: float16 softmax.  Shape (pred_rows, pred_cols, num_labels)
    """
    if DEBUG:
      print(f'p Masks grid: {self.grid_shape}'
            f' of {self.lay_mask.compute_output_shape(0)}', file=sys.stdout)

    # Check image
    assert image.shape[0] == 1
    if DEBUG:
      print('p Image shape:', image.shape, file=sys.stdout)

    # Array for result
    grid_array = tf.TensorArray(tf.float32, size=self.num_results // self.batch)

    # Compute with each mask
    i = tf.constant(0)
    for coords in self.ten_coords:
      mask = self.lay_mask(coords)
      logit = self.model([image, mask])
      softmax = tf.nn.softmax(logit)
      grid_array = grid_array.write(i, softmax)
      i = tf.add(i, 1)

    # Concat results
    softmaxes = grid_array.concat()

    # Reshape to grid (rows, cols, labels)
    grid = tf.reshape(softmaxes, # softmax is (441, 10) for Fashion
                      self.grid_shape + (self.num_labels,))
    if DEBUG:
      print('p softmax grid shape:', grid.shape, file=sys.stdout, flush=True)

    ret = tf.dtypes.cast(grid, tf.float16)
    return ret

  @tf.function
  def predict_batch(self, batch):
    """Predict for batch of images. Return: float16 softmax prediction grids."""
    return tf.map_fn(
      lambda x: self.predict(x[tf.newaxis]),
      batch, fn_output_signature=tf.float16)

  def __repr__(self):
    res = 'GridPred\n'
    f' Num results: {self.num_results}'
    f' Grid shape: {self.grid_shape}'
    f' Coords [0]: {self.ten_coords[0]}'
    f' Model: {self.model}\n'
    f' Mask Layer: {self.lay_coords.grid_shape}'
    return res
