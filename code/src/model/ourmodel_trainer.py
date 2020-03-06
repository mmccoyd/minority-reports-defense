## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Model to (randomly occlude) train image -> softmax."""

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input

import model.lib.coords as coords
import model.lib.sparse_v3 as sparse
import model.lib.mask_ones as mask_ones

DEBUG = True

class TrainerModel(tf.keras.Model):
  """Train wrapped sparse model using random occludes. Input is just images."""

  def __init__(self, inner_model: tf.keras.Model, occlude_sz: int):
    """Wrap untrained, or not sparse trained, model. Setup occlude size.

    inner_model: model [image, sparse] -> logit for label classes
    occlude_sz: size to use in random occlude of input for train/predict"""
    super().__init__(name='TrainerModel')

    # Save args
    self.inner_model = inner_model
    self.image_shape = inner_model.layers[0].input_shape[0][1:]#[row, col, chan]
    self.occlude_sz = occlude_sz

    # Layers to feed mask
    grid_rows = self.image_shape[0] - occlude_sz + 1
    self.lay_coords = coords.Coords(grid_rows)
    self.lay_masks = sparse.SparseLayer(self.image_shape, occlude_sz)
    self.lay_ones = mask_ones.MaskOnes(self.image_shape[:2])

  @tf.function
  def call(self, image, training=False):#input shape `[None, rows, cols, chans]`
    """Randomly occlude in training, otherwise use all pixels. -> softmax."""

    if training:
      # Random occlude sparse mask, zero image with mask
      coords = self.lay_coords(image)
      mask = self.lay_masks(coords)
      image = image * mask
    else:
      # Mask of all ones
      mask = self.lay_ones(image)

    if DEBUG:
      print(f'TrainerModel call:'
            f' image: {image.shape}, mask {mask.shape}', flush=True)

    # Predict
    logit = self.inner_model([image, mask])
    softmax = tf.nn.softmax(logit)
    return tf.dtypes.cast(softmax, tf.float16)
