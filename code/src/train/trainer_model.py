## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Wrap client model, augment data, occlude randomly. imgage -> softmax."""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.layers.experimental import preprocessing

from defend.lib import coords, mask_ones
import defend.lib.sparse_v2 as sparse

LOG = 1  # Levels: 0, 1, 2

class TrainerModel(models.Model):
  """Train provided sparse model using random occludes. Input is just images."""
  # pylint: disable=too-many-ancestors, too-many-locals

  def __init__(self,
               input_shape,
               client_model: tf.keras.Model,
               occlude_sz: int,
               stride: int,
               use_occlude: bool = True):
    """Wrap untrained, or not sparse trained, model. Setup occlude size.

    - Input: image with shape `[None, rows, cols, chans]`
    - Output: softmax

    Args:
    - input_shape: shape of one image (rows, cols, chan)
    - client_model: model [image, sparse] -> logits of image dataset classes
    - occlude_sz: size to use in random occlude of input for train/predict
    - use_occlude: whether to occlude in training (default: True)

    Optionally randomly occlude. TODO: in training, otherwise use all pixels.
    """
    # Data image placeholder and shape
    place_image = layers.Input(shape=input_shape, name='image')
    ten_image = place_image

    # Model input shape
    model_shape = client_model.layers[0].input_shape[0][1:]#[row, col, chan]
    rows, cols, _ = model_shape

    # Data augmentation
    augment = client_model.mr_expected_data_augment()
    ten_image = augment(ten_image)
    print(f'\nData Augment:\n{augment.__doc__}\n')

    # Mask: occlude or all ones
    if use_occlude:  # (and training)   Feed random occludes
      grid_rows = rows - occlude_sz + 1  # Assuming a square image...
      ten_coords = coords.Coords(grid_rows)(ten_image) # dummy input
      ten_mask = sparse.SparseLayer(model_shape, occlude_sz)(ten_coords)
      ten_image = ten_image * ten_mask
    else:
      ten_mask = mask_ones.MaskOnes(model_shape[:2])(ten_image) # dummy input

    # Apply client model and softmax
    ten_logits = client_model([ten_image, ten_mask])
    ten_softmax = layers.Softmax()(ten_logits)

    # Set parent to do the work
    super().__init__(inputs=place_image, outputs=ten_softmax,
                     name='TrainerModel')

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
