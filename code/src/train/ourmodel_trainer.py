## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Train a client model, (image, sparse) -> class logit, with random occlude."""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.layers.experimental import preprocessing

import defend.lib.coords as coords
import defend.lib.sparse_v3 as sparse
import defend.lib.mask_ones as mask_ones

LOG = 1  # Levels: 0, 1, 2

class TrainerModel(tf.keras.Model):
  """Train provided sparse model using random occludes. Input is just images."""

  def __init__(self,
               inner_model: tf.keras.Model,
               occlude_sz: int,
               train_use_occlude: bool = True):
    """Wrap untrained, or not sparse trained, model. Setup occlude size.

    Args:
    - inner_model: model [image, sparse] -> image dataset class logits
    - occlude_sz: size to use in random occlude of input for train/predict
    - train_use_occlude: whether to occlude in training (default: True)
    """
    super().__init__(name='TrainerModel')

    # Save args
    self.inner_model = inner_model
    self.image_shape = inner_model.layers[0].input_shape[0][1:]#[row, col, chan]
    self.occlude_sz = occlude_sz
    self.train_use_occlude = train_use_occlude

    # Layers to feed mask
    #grid_rows = self.image_shape[0] - occlude_sz + 1
    #self.lay_coords = coords.Coords(grid_rows)
    #self.lay_masks = sparse.SparseLayer(self.image_shape, occlude_sz)
    self.lay_ones = mask_ones.MaskOnes(self.image_shape[:2])

    # Image preprocessing
    rows, cols, _ = self.image_shape
    self.lay_crop = preprocessing.RandomCrop(rows, cols)
    self.lay_flip = preprocessing.RandomFlip(mode='horizontal')
    #self.lay_contrast = preprocessing.RandomContrast(0.1)

    if LOG >= 1:
      print(self)

  @tf.function
  def call(self, image, training=False):#input shape `[None, rows, cols, chans]`
    """Randomly occlude in training, otherwise use all pixels. Return logit."""
    # Occlude if use_occlude and training, otherwise mask is all ones

    # Preprocess
    image = self.lay_crop(image)
    image = self.lay_flip(image)
    #image = self.lay_contrast(image)

    # Mask or fake it
    if self.train_use_occlude and training:
      mask = self.lay_masks(self.lay_coords(image))
      image = image * mask
    else:
      mask = self.lay_ones(image)

    if LOG >= 2:
      print(f'TrainerModel call:'
            f' image: {image.shape}, mask {mask.shape}', flush=True)

    # Return logit
    return self.inner_model([image, mask])

  def __repr__(self):
    parent = super().__repr__()
    rep = ('\nTrainerModel: '
           f'image_shape: {self.image_shape}, '
           f'occlude_size: {self.occlude_sz}, '
           f'train_use_occlude: {self.train_use_occlude}\n'
           f' {parent}\n'
           f' inner model: {self.inner_model}'
    )
    return rep
