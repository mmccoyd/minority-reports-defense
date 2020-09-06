## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Prediction functions on image tensors."""

import sys
from typing import Tuple

import numpy as np
import tensorflow as tf

DEBUG = False

class OccludeGridPredictor(object):
  """Return float16 softmax prediction grid."""
  # pylint: disable=too-many-arguments
  # TODO move into DefenderModel with new mask creation layers.

  def __init__(self,
               model,
               feature_shape: Tuple[int, int, int],
               patch_sz: int,
               occlude_sz: int,
               stride: int,
               num_labels):
    """Create array of masks (image_rows, image_cols, 1)."""
    self.model = model

    ###
    # Grid of masks (saved as 1D array, not grid)

    # Shape of one mask
    mask_shape = feature_shape[:2] + (1,)
    # Shape of grid for each occule we will do
    grid_rows = (feature_shape[0] - occlude_sz + 1) // stride
    grid_cols = (feature_shape[1] - occlude_sz + 1) // stride
    # Array of masks of all ones
    masks = np.ones((grid_rows, grid_cols) + mask_shape, dtype=np.float32)
    # Zero occluded areas
    for row in range(grid_rows):
      for col in range(grid_cols):
        img_row = row * stride
        img_col = col * stride
        masks[row, col,
              img_row:img_row + occlude_sz,
              img_col:img_col + occlude_sz, :] = 0.0
    # Reshape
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
    if DEBUG:
      print('p Masks shape:', self.masks.shape, file=sys.stdout)
      tf.print('t Masks shape:', self.masks.shape)

    # Check image
    assert image.shape[0] == 1
    if DEBUG:
      print('p Image shape:', image.shape, file=sys.stdout)
      tf.print('t Image shape:', image.shape)

    # Broadcast image to number of masks
    image = tf.broadcast_to(image, self.masks.shape[:3] + image.shape[3:])
    if DEBUG:
      print('p Image shape:', image.shape, file=sys.stdout)
      tf.print('t Image shape:', image.shape)

    # Logit
    logit = self.model([image, self.masks])
    if DEBUG:
      print('p Logit shape:', logit.shape, file=sys.stdout)
      tf.print('t Logit shape:', logit.shape)

    # Softmax
    softmax = tf.nn.softmax(logit)
    if DEBUG:
      print('p Softmax shape:', softmax.shape, file=sys.stdout, flush=True)
      tf.print('t Softmax shape:', softmax.shape)

    # Reshape to grid
    grid = tf.reshape(softmax, # softmax is (441, 10) for Fashion
                      (self.grid_rows, self.grid_cols, self.num_labels))
    return tf.dtypes.cast(grid, tf.float16)

  @tf.function
  def predict_batch(self, batch):
    """Predict for batch of images. Return: float16 softmax prediction grids."""
    return tf.map_fn(
      lambda x: self.predict(x[tf.newaxis]),
      batch, fn_output_signature=tf.float16)

  def __repr__(self):
    res = 'GridPred\n'
    if self.model:
      res += f' Model: {self.model}\n'
    if self.masks is not None:
      res += f' Masks: {self.masks.shape}, type: {type(self.masks)}\n'
    return res
