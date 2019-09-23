## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Simple model takes (image, sparse), but ignores sparse. For debuging."""

import os

import tensorflow as tf
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.models import Model

from model.model_base import OurModel
import util.tensor  # for LayerImgToStr, _d_print

INPUT_SHAPE = (28, 28, 1) #data.set_mnist.SHAPE
NUM_LABELS = 10 # data.set_mnist.NUM_LABELS,

DEBUG = False

class MnistBaseSingle(OurModel):
  """Base for MNIST CNNs. Defines input_shape. Children define layer logic."""
  # pylint: disable=too-few-public-methods
  input_shape = INPUT_SHAPE  # For parent constructor

class BatchNormSingle(MnistBaseSingle):
  """Keras MNIST CNN + BatchNormal   not 2x Dropout"""
  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    del s_ten

    con1 = 32
    con2 = 64
    den1 = 128
    print('CNN {}: con:{} BN con:{} BN dense:{} BN BN'.format(
      type(self).__name__, con1, con2, den1))

    f_ten = Conv2D(con1, (3, 3), use_bias=False)(f_ten)
    f_ten = BatchNormalization()(f_ten)
    f_ten = Activation('relu', name='relu-1')(f_ten)

    f_ten = Conv2D(con2, (3, 3), use_bias=False)(f_ten)
    f_ten = BatchNormalization()(f_ten)
    f_ten = Activation('relu', name='relu-2')(f_ten)

    f_ten = MaxPooling2D(pool_size=(2, 2))(f_ten)
    f_ten = Flatten()(f_ten)

    f_ten = Dense(den1, use_bias=False)(f_ten)
    f_ten = BatchNormalization(axis=1)(f_ten)
    f_ten = Activation('relu', name='relu-3')(f_ten)

    f_ten = Dense(NUM_LABELS, use_bias=False)(f_ten)
    f_ten = BatchNormalization(axis=1, name='logit')(f_ten)

    return f_ten
