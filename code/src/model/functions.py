## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Prediction functions on image tensors."""

import sys
from typing import Tuple

import numpy as np
import tensorflow as tf

import lib.layer.mask.mask_ones as mask_ones

DEBUG = False

class AllPixelPredictor(object):
  """Predicts softmax on batch of [image].

  Holds model.  Creates own mask of ones.
  """
  def __init__(self, model, image_shape : Tuple[int, int, int]):
    """Store model. Create mask."""
    self.model = model
    self.mask = mask_ones.MaskOnes(image_shape[:2])

  @tf.function
  def predict_batch(self, image):
    """Predict on images, returning float16 softmax."""
    logit = self.model.predict_on_batch([image, self.mask(image)])
    return tf.dtypes.cast(tf.nn.softmax(logit), tf.float16)


class OccludeGridPredictor(object):
  """Return float16 softmax prediction grid."""

  def __init__(self,
               model,
               feature_shape: Tuple[int, int, int],
               occlude_sz: int,
               num_labels):
    """Create array of masks (image_rows, image_cols, 1)."""
    self.model = model

    # Grid of masks (saved as 1D array, not grid)
    mask_shape = feature_shape[:2] + (1,)
    grid_rows = feature_shape[0] - occlude_sz + 1
    grid_cols = feature_shape[1] - occlude_sz + 1
    masks = np.ones((grid_rows, grid_cols) + mask_shape,
                    dtype=np.float32)
    for row in range(grid_rows):
      for col in range(grid_cols):
        masks[row, col, row:row + occlude_sz, col:col + occlude_sz, :] = 0.0
    self.masks = tf.constant(np.reshape(
      masks, ((grid_rows * grid_cols,) + mask_shape)))

    # To reshape predictons to grid
    self.grid_rows = grid_rows
    self.grid_cols = grid_cols
    self.num_labels = num_labels

  @tf.function
  def predict(self, image):
    """Match image with each mask, feed to model, reshape softmax into grid.

    args:
    - image - batch of one image (1, img_rows, img_cols, channels)

    Returns: float16 softmax.  Shape (pred_rows, pred_cols, num_labels)
    """
    assert image.shape[0] == 1
    if DEBUG:
      print('p Image shape:', image.shape, file=sys.stderr)
      tf.print('t Image shape:', image.shape)

    softmax = tf.nn.softmax(self.model([image, self.masks])) #image is broadcast
    if DEBUG:
      print('p Softmax shape:', softmax.shape, file=sys.stdout)
      tf.print('t Softmax shape:', softmax.shape)

    grid = tf.reshape(softmax, # softmax is (441, 10) for Fashion
                      (self.grid_rows, self.grid_cols, self.num_labels))
    return tf.dtypes.cast(grid, tf.float16)

  @tf.function
  def predict_batch(self, batch):
    """Predict for batch of images. Return: float16 softmax prediction grids."""
    return tf.map_fn(
      lambda x: self.predict(x[tf.newaxis]),
      batch, dtype=tf.float16)

  def __repr__(self):
    res = 'GridPred\n'
    if self.model:
      res += f' Model: {self.model}\n'
    if self.masks is not None:
      res += f' Masks: {self.masks.shape}, type: {type(self.masks)}\n'
    return res
