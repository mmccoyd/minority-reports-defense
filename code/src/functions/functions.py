## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Prediction functions on image tensors."""

from typing import Tuple

import numpy as np
import tensorflow as tf

import layer.mask.mask_ones

class AllPixelPredictor(object):
  """Predicts softmax on batch of [image].

  Holds model.  Creates own mask of ones.
  """
  def __init__(self, model, image_shape : Tuple[int, int, int]):
    """Store model. Create mask."""
    self.model = model
    self.mask = layer.mask.mask_ones.MaskOnes(image_shape)

  @tf.function
  def predict_batch(self, image):
    """Predict on images, returning softmax."""
    logit = self.model.predict_on_batch([image, self.mask(image)])
    return tf.nn.softmax(logit)


class OccludeGridPredictor(object):
  """Return softmax prediction grid for one image."""

  def __init__(self,
               model,
               feature_shape: Tuple[int, int, int],
               occlude_sz: int,
               num_labels):
    """Create array of masks (image_rows, image_cols, 1)."""
    self.model = model
    self.mask_shape = feature_shape[:2] + (1,)
    self.occlude_sz = occlude_sz
    self.num_labels = num_labels

    # Grid of masks
    grid_rows = feature_shape[0] - occlude_sz + 1
    grid_cols = feature_shape[1] - occlude_sz + 1
    self.masks = np.ones((grid_rows, grid_cols) + self.mask_shape,
                         dtype=np.float32)
    for row in range(grid_rows):
      for col in range(grid_cols):
        self.masks[row, col,
                   row:row + occlude_sz, col:col + occlude_sz, :] = 0.0

    # Grid for result
    self.grid = np.zeros((grid_rows, grid_cols, self.num_labels), np.float16)

  def predict(self, image):
    """Match image with each mask, feed to model, reassemble into grid.

    args:
    - image - batch of one image (1, img_rows, img_cols, 1)
    """
    for i, row in enumerate(self.masks):
      for j, mask in enumerate(row):
        logit = self.model([image, mask[np.newaxis,:]])
        self.grid[i, j] = tf.nn.softmax(logit)
    return self.grid

  def __repr__(self):
    res = 'GridPred\n'
    if self.model:
      res += f' Model: {self.model}\n'
    if self.masks is not None:
      res += f' Masks: {self.masks.shape}, type: {type(self.masks)}\n'
    return res
