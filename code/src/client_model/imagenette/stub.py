## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Stub model to test dataset throughput. Uses SpaConv."""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import imagenet_utils
import tensorflow_addons as tfa

from client_model import SpaConv2D, util
from client_model.imagenette import NUM_LABELS

DEBUG = False

class Stub(models.Model):
  """Toy model for debug. Uses SpaConv. [image, sparsity] -> logit."""

  def mr_expected_data_preprocess(_self):
    return util.preprocess_to_zero_one

  def mr_expected_data_augment(self):
    model_shape = self.layers[0].input_shape[0][1:]#[row, col, chan]
    rows, cols, _ = model_shape
    return util.augment_by_crop(rows, cols)

  def mr_suggested_optimizer(_self, batches_per_epoch):
    """Suggested optimizer is RAdam w/ exp. decay 1e-3, 0.95, once per epoch."""
    opt = optimizers.Adam( # shows NaN, w/ batch norm
    #opt = tfa.optimizers.RectifiedAdam(  # also shows NaN in debugger
      learning_rate=optimizers.schedules.ExponentialDecay(
        1e-3, batches_per_epoch, 0.95),
    )
    #opt = tfa.optimizers.Lookahead(opt, sync_period=2, slow_step_size=0.8)
    # Lookahead is not helping and creates 3x NaNs. In hurts if sync=6 step=0.5
    return opt

  ############
  def __init__(self, input_size: int):
    """Create SpaConv layers. Pass input/output to parent.

    Arg: input_size is length of square image side. Channels = 3 is assumed.
    """
    print(f'{type(self).__module__}.{type(self).__name__}: input:{input_size}')

    # Image shape
    input_shape = (input_size, input_size, 3)

    # Inputs
    place_image = layers.Input(shape=input_shape, name='Image',)
    place_sparse = layers.Input(shape=input_shape[:2] + (1,),
                                name='input_sparse')
    f_ten, s_ten = place_image, place_sparse

    maps = 40
    # Simple conv-bn-relu layers, each producing only a few feature maps
    for lay in range(2):
      f_ten, s_ten = SpaConv2D(
        maps, (3, 3), strides=(3, 3), use_bias=False,
        name=f'Conv-{lay}')([f_ten, s_ten])
      f_ten = layers.BatchNormalization(name=f'Bn-{lay}')(f_ten)
      f_ten = layers.LeakyReLU(name=f'Ac-{lay}')(f_ten)

    # Dense to logit
    f_ten = layers.AveragePooling2D()(f_ten)
    f_ten = layers.Flatten()(f_ten)
    f_ten = layers.Dense(maps)(f_ten)
    logits = layers.Dense(NUM_LABELS)(f_ten)

    super().__init__(inputs=[place_image, place_sparse], outputs=logits)

    # Save members (once have Functional parent)
    self.mr_input_shape = input_shape

  def mr_set_convs_trainable(self, _level: int = 0):
    """Does nothing."""
    pass

  def get_config(self):
    config = {'input_size': self.mr_input_shape[0]}
    base_config = super().get_config()
    return dict(list(base_config.items()) + list(config.items()))
