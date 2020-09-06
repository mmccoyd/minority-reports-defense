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
               occlude_sz: int,
               stride: int,
               num_labels):
    """Create array of masks (image_rows, image_cols, 1)."""
    self.model = model

    # Layer to create masks
    self.lay_masks = lib.MaskGrid2D(feature_shape, patch_sz, stride)
    self.mask_elements = self.lay_masks.num_elements()
    if DEBUG:
      print(f'p Lay Masks: {self.lay_masks}', file=sys.stdout)

    # To reshape predictons to grid
    self.num_labels = num_labels

  @tf.function
  def predict(self, image):
    """Match image with each mask, feed to model, reshape softmax into grid.

    args:
    - image - batch of one image (1, img_rows, img_cols, channels)

    Returns: float16 softmax.  Shape (pred_rows, pred_cols, num_labels)
    """
    if DEBUG:
      print(f'p Masks grid: {self.lay_masks.grid_shape}'
            f' of {self.lay_masks.compute_output_shape(0)}', file=sys.stdout)

    # Check image
    assert image.shape[0] == 1
    if DEBUG:
      print('p Image shape:', image.shape, file=sys.stdout)

    # Get masks (all off them)
    ten_masks = self.lay_masks([1])
    if DEBUG:
      print('p Masks shape:', ten_masks.shape, file=sys.stdout)

    # Broadcast image to number of masks
    new_shape = (self.mask_elements,) + image.shape[1:]
    print('new shape', new_shape, file=sys.stdout, flush=True)
    image = tf.broadcast_to(image, new_shape)
    if DEBUG:
      print('p Image shape:', image.shape, file=sys.stdout)

    # Logit
    logit = self.model([image, ten_masks])
    if DEBUG:
      print('p Logit shape:', logit.shape, file=sys.stdout)

    # Softmax
    softmax = tf.nn.softmax(logit)
    if DEBUG:
      print('p Softmax shape:', softmax.shape, file=sys.stdout, flush=True)

    # Reshape to grid (rows, cols, labels)
    grid = tf.reshape(softmax, # softmax is (441, 10) for Fashion
                      self.lay_masks.grid_shape() + (self.num_labels,))
    if DEBUG:
      print('p softmax grid shape:', grid.shape, file=sys.stdout, flush=True)

    return tf.dtypes.cast(grid, tf.float16)

  @tf.function
  def predict_batch(self, batch):
    """Predict for batch of images. Return: float16 softmax prediction grids."""
    return tf.map_fn(
      lambda x: self.predict(x[tf.newaxis]),
      batch, fn_output_signature=tf.float16)

  def __repr__(self):
    res = 'GridPred\n'
    res += f' Model: {self.model}\n'
    res += f' Mask Layer: {self.lay_masks.grid_shape()}'
    return res
