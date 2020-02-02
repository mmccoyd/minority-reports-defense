## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Make simple mnist (logit) model. To test SpaInvConv, with eager."""

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.models import Model

from lib.layer.spaconv import SpaConv2D

IMAGE_DTYPE = tf.float32
INPUT_SHAPE = (28, 28, 1)
NUM_LABELS = 10

def make_model(_model_name: str, expects_sparse: bool = True) -> Model:
  """Make a simple mnist model. To test SpaInvConv, using eager mode."""
  # Args are here to match API in model2_mnist.
  assert expects_sparse == True
  del expects_sparse
  del _model_name

  # Image input
  ten_feature = Input(shape=INPUT_SHAPE, dtype=IMAGE_DTYPE, name='input_image')
  ten_sparsity = Input(shape=INPUT_SHAPE, dtype=IMAGE_DTYPE, name='sparsity',)
  inputs = [ten_feature, ten_sparsity]

  con1 = 32
  con2 = 64
  den1 = 128
  print(f'CNN : conv{con1}-BN  conv{con2}-BN MaxPool dense{den1}-BN')

  f_ten, s_ten = SpaConv2D(con1, (3, 3), use_bias=False, name='1-CV')(inputs)
  f_ten = BatchNormalization(name='1-BN')(f_ten)
  f_ten = Activation('relu', name='1-relu')(f_ten)

  f_ten, s_ten = SpaConv2D(con2, (3, 3), use_bias=False, name='2-CV')(
    [f_ten, s_ten])
  f_ten = BatchNormalization(name='2-BN')(f_ten)
  f_ten = Activation('relu', name='2-relu')(f_ten)

  f_ten = MaxPooling2D(pool_size=(2, 2))(f_ten)
  f_ten = Flatten()(f_ten)

  f_ten = Dense(den1, use_bias=False, name='Dense-1')(f_ten)
  f_ten = BatchNormalization(axis=1, name='Dense-BN')(f_ten)
  f_ten = Activation('relu', name='Dense-relu')(f_ten)

  f_ten = Dense(NUM_LABELS, name='logit')(f_ten)

  model = Model(inputs=inputs, outputs=f_ten, name='mnist_batch_norm')
  return model
