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


import tensorflow.keras.backend as K
from tensorflow.python.keras import initializers

IMAGE_DTYPE = tf.float32
INPUT_SHAPE = (28, 28, 1)
NUM_LABELS = 10

EPSILON = 1e-7

class SpaConv2D(tf.keras.layers.Layer):
  def __init__(self, filters: int, kernel_size: Tuple, use_bias: bool=True,
               id=0, **kwargs):
    super(SpaConv2D, self).__init__(**kwargs)
    self.ident = id

    self.mult = Multiply(name=f'{self.ident}-SpInvCv-in-feat')
    self.f_conv = Conv2D(filters, kernel_size, use_bias=use_bias,
                   name=f'{self.ident}-SpInvCv-out')

    self.counts = Conv2D(1, kernel_size,
                         use_bias=True,
                         kernel_initializer=initializers.Ones(),
                         bias_initializer=initializers.Constant(EPSILON),
                         trainable=False,
                         name=f'{self.ident}-SpInvCv-counts')
    self.normalize = Lambda(lambda f_c: tf.divide(f_c[0], f_c[1]),
                            name=f'{self.ident}-SpInvCv-out-normed')

    self.max_pool = MaxPooling2D(pool_size=kernel_size, strides=(1,1),
                                 name=f'{self.ident}-SpInvCv-out-sparse')

  def __call__(self, inputs):
    feature, sparse = inputs
    print('Feature', feature, 'sparse', sparse)


    # Ensure feature really is sparse where we are told (just as check)
    feature = self.mult([feature, sparse])

    # Conv: features
    outputs = self.f_conv(feature)

    # Conv: sparsity counts
    counts = self.counts(sparse)
    print('Counts', counts)

    # Normalize output by number of features present
    outputs = self.normalize([outputs, counts])
    print('Outputs', outputs)

    sparse_out = self.max_pool(sparse)
    print('Sparse out', sparse_out)

    return outputs, sparse_out

def make_model(model_name):
  # Image input
  ten_feature = Input(shape=INPUT_SHAPE, dtype=IMAGE_DTYPE, name='input_image')
  ten_sparsity = Input(shape=INPUT_SHAPE, dtype=IMAGE_DTYPE, name='sparsity',)
  inputs = [ten_feature, ten_sparsity]

  con1 = 32
  con2 = 64
  den1 = 128
  print(f'CNN : conv{con1}-BN  conv{con2}-BN MaxPool dense{den1}-BN')

  #ten = Conv2D(con1, (3, 3), use_bias=False, name='1-CV')(f_ten)
  f_ten, s_ten = SpaConv2D(con1, (3, 3), use_bias=False, id='1-CV')(inputs)
  f_ten = BatchNormalization(name='1-BN')(f_ten)
  f_ten = Activation('relu', name='1-relu')(f_ten)

  f_ten, s_ten = SpaConv2D(con2, (3, 3), use_bias=False, id='2-CV')(
    [f_ten, s_ten])
  #f_ten = Conv2D(con2, (3, 3), use_bias=False, name='2-CV')(f_ten)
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
