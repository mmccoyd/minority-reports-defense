## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Make mnist (logit) model, simple for eager."""
from typing import Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Multiply, Add, Lambda
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.models import Model

IMAGE_DTYPE = tf.float32
INPUT_SHAPE = (28, 28, 1)
NUM_LABELS = 10


class SpaConv2D(tf.keras.layers.Layer):
  def __init__(self, filters: int, kernel_size: Tuple, use_bias: bool=True,
               **kwargs):
    super(SpaConv2D, self).__init__(**kwargs)
    self.ident = 1

    self.mult = Multiply()
    self.f_conv = Conv2D(filters, kernel_size, use_bias=use_bias,
                   name=f'{self.ident}-SP-CV-f')

  def __call__(self, inputs):
    feature, sparsity = inputs
    checked = self.mult([feature, sparsity])
    return self.f_conv(checked)

def make_model(model_name):
  # Image input
  ten_feature = Input(shape=INPUT_SHAPE, dtype=IMAGE_DTYPE, name='input_image')
  ten_sparsity = Input(shape=INPUT_SHAPE, dtype=IMAGE_DTYPE, name='sparsity',)
  model_inputs = [ten_feature, ten_sparsity]

  con1 = 32
  con2 = 64
  den1 = 128
  print(f'CNN : conv{con1}-BN  conv{con2}-BN MaxPool dense{den1}-BN')

  #ten = Conv2D(con1, (3, 3), use_bias=False, name='1-CV')(f_ten)
  ten = SpaConv2D(con1, (3, 3), use_bias=False, name='1-CV')(model_inputs)


  ten = BatchNormalization(name='1-BN')(ten)
  ten = Activation('relu', name='1-relu')(ten)

  ten = Conv2D(con2, (3, 3), use_bias=False, name='2-CV')(ten)
  ten = BatchNormalization(name='2-BN')(ten)
  ten = Activation('relu', name='2-relu')(ten)

  ten = MaxPooling2D(pool_size=(2, 2))(ten)
  ten = Flatten()(ten)

  ten = Dense(den1, use_bias=False, name='Dense-1')(ten)
  ten = BatchNormalization(axis=1, name='Dense-BN')(ten)
  ten = Activation('relu', name='Dense-relu')(ten)

  f_ten = Dense(NUM_LABELS, name='logit')(ten)

  model = Model(inputs=model_inputs, outputs=f_ten, name='mnist_batch_norm')
  return model
