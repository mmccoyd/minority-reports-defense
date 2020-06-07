## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Model to retrain pretrained VGG16 model on Imagenette."""

import numpy as np
import tensorflow as tf
import tensorflow.keras as keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import LearningRateScheduler

from client_model.spaconv import SpaConv2D
import client_model.imagenette
import lib.util.tensor as tensor # for LayerImgToStr, _d_print

_d_print = tensor._d_print

DEBUG = True

class Head(client_model.imagenette.ImagenetteBase):
  """Simple head for Imagenette VGG16 CNN.

  From https://www.analyticsvidhya.com/blog/2020/02/learn-image-classification-cnn-convolutional-neural-networks-3-datasets/
  """

  def suggested_optimizer(_self, batches_per_epoch):
    opt = keras.optimizers.Adam()
    print(f'Client optimizer: {opt.get_config()}', flush=True)
    return opt

  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""

    print('CNN {}'.format(type(self).__name__))

    # Pretrained lower layers
    lower_model = keras.applications.VGG16(
      include_top = False,
      input_shape=client_model.imagenette.INPUT_SHAPE,
      weights = "imagenet")
    lower_model.trainable = False

    ten = lower_model(f_ten)
    ten = layers.Flatten()(ten)
    ten = layers.Dense(100, activation='relu')(ten)
    ten = layers.Dropout(0.5)(ten)
    ten = layers.BatchNormalization()(ten)
    ten = layers.Dense(client_model.imagenette.NUM_LABELS)(ten)

    return ten
