## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
CIFAR10 CNNs

Subclasses:
* Simple - as starter
"""

import os

import tensorflow as tf
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Lambda
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.models import Model

from lib.layer.spaconv import SpaConv2D
from model.model_base import OurModel
import lib.util.tensor as tensor # for LayerImgToStr, _d_print

_d_print = tensor._d_print
_d_print = lambda a, b: 0

INPUT_SHAPE = (32, 32, 3) #data.set_mnist.SHAPE
NUM_LABELS = 10 # data.set_mnist.NUM_LABELS,

DEBUG = False

class Cifar10Base(OurModel):
  """Base for CIFAR10 CNNs. Defines input_shape. Children define layer logic."""
  # pylint: disable=too-few-public-methods
  input_shape = INPUT_SHAPE  # For parent constructor


class Simple(Cifar10Base):
  """75% accuracy from Kearas

  https://keras.io/examples/cifar10_cnn/
  """
  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    #
    cn1 = 32, (3, 3)
    cn2 = 32, (3, 3)
    drop1 = 0.25

    cn3 = 64, (3, 3)
    cn4 = 64, (3, 3)
    drop2 = 0.25

    dn1 = 512
    drop3 = 0.5

    print('CNN {}: con:{} BN con:{} BN dense:{} BN BN'.format(
      type(self).__name__, cn1, cn2, dn1))

    # Conv set 1
    ten = Conv2D(cn1[0], cn1[1], use_bias=False, padding='same')(f_ten)
    ten = BatchNormalization()(ten)
    ten = Activation('relu', name='relu-1')(ten)

    ten = Conv2D(cn2[0], cn2[1], use_bias=False)(ten)
    ten = BatchNormalization()(ten)
    ten = Activation('relu', name='relu-2')(ten)

    ten = MaxPooling2D(pool_size=(2, 2))(ten)
    ten = Dropout(drop1, name='F-Drop1')(ten)

    # Conv set 2 (same but 64)
    ten = Conv2D(cn3[0], cn3[1], use_bias=False, padding='same')(f_ten)
    ten = BatchNormalization()(ten)
    ten = Activation('relu', name='relu-3')(ten)

    ten = Conv2D(cn4[0], cn4[1], use_bias=False)(ten)
    ten = BatchNormalization()(ten)
    ten = Activation('relu', name='relu-4')(ten)

    ten = MaxPooling2D(pool_size=(2, 2))(ten)
    ten = Dropout(drop2, name='F-Drop2')(ten)

    # Dense
    ten = Flatten()(ten)
    ten = Dense(dn1, use_bias=False)(ten)
    ten = BatchNormalization(axis=1)(ten)
    ten = Activation('relu', name='relu-d')(ten)
    ten = Dropout(drop3, name='F-Drop3')(ten)

    ten = Dense(NUM_LABELS, use_bias=False, name='logit')(ten)

    return ten
