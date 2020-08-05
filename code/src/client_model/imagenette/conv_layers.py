## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""VGG16-BN conv layers, with spa inv conv."""

import numpy as np
import tensorflow as tf
from tensorflow.keras import models
from tensorflow.keras import layers
from tensorflow.keras.callbacks import LearningRateScheduler

from client_model.imagenette import util

#_d_print = tensor._d_print

DEBUG = True

class ConvLayers(models.Model):
  """ [image, sparsity] -> logit."""

  def __init__(self, input_shape):
    place_image = layers.Input(shape=input_shape, name='Image',)
    place_sparsity = layers.Input(shape=input_shape[:2] + (1,),
                                  name='Sparsity',)

    logits, _s_ten = util.make_conv(place_image, place_sparsity)

    super().__init__(inputs=[place_image, place_sparsity], outputs=logits)
