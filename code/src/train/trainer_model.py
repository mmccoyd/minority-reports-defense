## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Augment data, occlude randomly, feed to client model. imgage -> softmax."""

from tensorflow.keras import layers, models

import defend.lib
import defend.lib.sparse_v3 as sparse

class TrainerModel(models.Model):
  """Augment and occlude to train sparse client model. Input is just images.

  - Augment using client model's augment method.
  - Occlude randomly if occlude_sz > 0.
  """
  # pylint: disable=too-many-ancestors, too-many-locals

  def __init__(self,
               input_shape,
               client_model: models.Model,
               occlude_sz: int):
    """Wrap untrained, or not sparse trained, model. Setup occlude size.

    - Input: image with shape `[None, rows, cols, chans]`
    - Output: softmax

    Args:
    - input_shape: shape of one image (rows, cols, chan) as get from dataset
    - client_model: model [image, sparse] -> logits of image dataset classes
    - occlude_sz: size to use in random occlude of input for train/predict

    Optionally randomly occlude. TODO: in training, otherwise use all pixels.
    """
    # Data image placeholder and shape
    place_image = layers.Input(shape=input_shape, name='image')
    ten_image = place_image

    # Data augmentation
    ten_image = client_model.mr_expected_data_augment()(ten_image)

    # Model input shape
    model_shape = client_model.layers[0].input_shape[0][1:]#[row, col, chan]
    rows, cols, _ = model_shape

    # Mask: occlude or all ones
    if occlude_sz > 0:  # (and training)   Feed random occludes
      grid_rows = rows - occlude_sz + 1  # Assuming a square image...
      ten_coords = defend.lib.CoordsRand(grid_rows)(ten_image) # dummy input
      #ten_mask = sparse.SparseLayer(model_shape, occlude_sz)(ten_coords)
      ten_mask = defend.lib.MaskSparse2D(model_shape, occlude_sz)(ten_coords)
      ten_image = ten_image * ten_mask
    else:
      ten_mask = defend.lib.MaskOnes(model_shape[:2])(ten_image) # dummy input

    # Client model logit, and softmax
    ten_logits = client_model([ten_image, ten_mask])
    ten_softmax = layers.Softmax()(ten_logits)

    # Set parent to do the work
    super().__init__(inputs=place_image, outputs=ten_softmax,
                     name='TrainerModel')

    # Save inputs needed for __rep__
    self.mr_client_model = client_model
    self.mr_occlude_sz = occlude_sz
    self.mr_pre_process = client_model.mr_expected_data_augment().__doc__

  def mr_set_pretrained_as_trainable(self, trainable: bool = True):
    """Set if any pretrained weights should be trainable."""
    self.mr_client_model.mr_set_convs_trainable(1 if trainable else 0)

  def __repr__(self):
    parent = super().__repr__()
    rep = ('\nTrainerModel: \n'
           f' {parent}\n'
           f'Data augment: {self.mr_pre_process}\n'
           f'Occlude_size: {self.mr_occlude_sz}\n '
           f'Client model: {self.mr_client_model}'
    )
    return rep
