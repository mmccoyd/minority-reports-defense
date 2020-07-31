## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Train client model, (image, sparse) -> class logit, with random occludes."""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.layers.experimental import preprocessing

import defend.lib.coords as coords
import defend.lib.sparse_v3 as sparse
import defend.lib.mask_ones as mask_ones

LOG = 1  # Levels: 0, 1, 2

class TrainerModel(models.Model):
  """Train provided sparse model using random occludes. Input is just images."""

  def __init__(self,
               input_shape,
               client_model: tf.keras.Model,
               occlude_sz: int,
               use_occlude: bool = True):
    """Wrap untrained, or not sparse trained, model. Setup occlude size.

    - Input: image with shape `[None, rows, cols, chans]`
    - Output: softmax

    Args:
    - input_shape: shape of one image (rows, cols, chan)
    - client_model: model [image, sparse] -> logits of image dataset classes
    - occlude_sz: size to use in random occlude of input for train/predict
    - train_use_occlude: whether to occlude in training (default: True)

    Optionally randomly occlude. TODO: in training, otherwise use all pixels.
    """
    # Data image placeholder and shape
    place_image = layers.Input(shape=input_shape, name='image')
    image = place_image

    # Model input shape
    model_shape = client_model.layers[0].input_shape[0][1:]#[row, col, chan]
    rows, cols, _ = model_shape

    # Preprocess image
    image = preprocessing.RandomFlip(mode='horizontal')(image, training=True)
    image = preprocessing.RandomRotation((-0.02, 0.02))(image, training=True)
    image = preprocessing.RandomZoom((-0.1, 0.1))(image, training=True)
    image = preprocessing.RandomCrop(rows, cols)(image, training=True)
    #image = preprocessing.RandomContrast(0.1)(image)

    # Mask: occlude or all ones
    #if self.train_use_occlude and training:
    #grid_rows = self.image_shape[0] - occlude_sz + 1
    #ten_coords = coords.Coords(grid_rows)(image) # image is dummy input
    #ten_mask = sparse.SparseLayer(self.image_shape, occlude_sz)(ten_coords)
    #  image = image * mask
    # else
    mask = mask_ones.MaskOnes(model_shape[:2])(image) # image is dummy input

    # Apply client model and softmax
    logits = client_model([image, mask])
    softmax = layers.Softmax()(logits)

    # Set parent to do the work
    super().__init__(inputs=place_image, outputs=softmax, name='TrainerModel')

    # Save our inputs
    self.mr_client_model = client_model
    self.mr_occlude_sz = occlude_sz
    self.mr_use_occlude = use_occlude

  def mr_set_pretrained_as_trainable(self, trainable: bool = True):
    """Set if any pretrained weights should be trainable."""
    self.mr_client_model.mr_set_convs_trainable(1 if trainable else 0)

  def __repr__(self):
    parent = super().__repr__()
    rep = ('\nTrainerModel: '
           f'image_shape: {self.mr_client_model.layers[0].image_shape[0][1:]}, '
           f'occlude_size: {self.mr_occlude_sz}, '
           f'use_occlude: {self.mr_use_occlude}\n'
           f' {parent}\n'
           f' client model: {self.mr_client_model}'
    )
    return rep
