## Copyright (C) 2017, 2018, 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
TinyMNIST CNN. TinyMNIST is 7x7 as small/fast debug tool.

Hacked down LeNet-5 based off tensorflow example.
"""

import os

import tensorflow as tf
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.models import Model

from tensorflow.keras.layers import Conv2D

from layer.spaconv import SpaConv2D
from model.model_base import OurModel
import util.tensor  # for LayerImgToStr

INPUT_SHAPE = (7, 7, 1) #data.set_mnist_tiny.SHAPE
NUM_LABELS = 10 # data.set_mnist_tiny.NUM_LABELS,

DEBUG = False

class MnistTinyBase(OurModel):
  """Base for MNIST CNNs. Defines input_shape. Children define layer logic."""
  # pylint: disable=too-few-public-methods
  input_shape = INPUT_SHAPE  # For parent constructor

class LeNet(MnistTinyBase):
  """Crude Tiny MNIST prediction CNN, for debugging."""
  # pylint: disable=too-few-public-methods

  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    # Hacked down Le-Net5
    con1 = 64
    den1 = 1024
    drop = 0.5
    print('CNN {}: con:{} dense:{} drop:{:4.2f}'.format(
       type(self).__name__, con1, den1, drop))

    fake = Conv2D(con1, (2, 2), use_bias=True)(s_ten)

    #f_ten, s_ten = Conv2D(con1, (2, 2), use_bias=True)([f_ten, s_ten])
    f_ten = Conv2D(con1, (2, 2), use_bias=True)(f_ten)
    f_ten = Activation('relu', name='relu-1')(f_ten)

    f_ten = MaxPooling2D(pool_size=(2, 2))(f_ten)
    #s_ten = MaxPooling2D(pool_size=(2, 2))(s_ten)  # never use

    f_ten = Flatten()(f_ten)
    #s_ten = Flatten()(s_ten)  # never use

    f_ten = Dense(1024, use_bias=True)(f_ten)
    f_ten = Activation('relu', name='relu-2')(f_ten)

    f_ten = Dropout(drop)(f_ten)

    f_ten = Dense(NUM_LABELS, use_bias=True, name='logit')(f_ten)

    return f_ten
