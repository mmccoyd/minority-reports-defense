## Copyright (C) 2019, 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

""""Sparsity invariant 2D convolution layer - as subclass of Model."""

from typing import Tuple
from functools import reduce

import tensorflow as tf
import tensorflow.keras.layers as layers
from tensorflow.python.keras.utils import conv_utils
from tensorflow.python.keras import constraints
from tensorflow.python.keras import initializers
from tensorflow.python.keras import regularizers
from tensorflow.python.ops import nn

from lib.util.tensor import debug_compute, debug_build

EPSILON = 1e-7

DEBUG = True

class SpaConv2D(tf.keras.Model):
  """2D Convolution that accounts for sparse/missing data.

  https://arxiv.org/abs/1708.06500, plus scaling up as if none were sparse.

  BUG: Issues saving, likely needs get_config.

  Arguments: The same as Conv2D except:
  - data_format, dilation_rate, activation, kernel_constraint
  - and some others.

  Implemented as subclass of Model.
  """
  def __init__(self,
               filters: int,
               kernel_size: Tuple,
               strides = (1, 1),
               padding = 'valid',

               use_bias: bool = True,

               kernel_initializer='glorot_uniform',
               bias_initializer='zeros',

               kernel_regularizer=None,
               bias_regularizer=None,

               bias_constraint=None,
               trainable=True,


    """Create layers used."""
    super(SpaConv2D, self).__init__(**kwargs)
    name = kwargs['name']

    kernel_size = conv_utils.normalize_tuple(kernel_size, 2, 'kernel_size')
    strides = conv_utils.normalize_tuple(strides, 2, 'strides')
    padding = conv_utils.normalize_padding(padding)

    self.use_bias = use_bias
    self.bias_initializer = initializers.get(bias_initializer)
    self.bias_regularizer = regularizers.get(bias_regularizer)
    self.bias_constraint = constraints.get(bias_constraint)

    self._spa_expect = reduce(lambda x, y: x*y, kernel_size)

    # Layers
    self._spa_clean = layers.Multiply(name=f'{name}-SpInvCv-in-feat')
    self._spa_conv = layers.Conv2D(filters, kernel_size,
                                   strides=strides,
                                   padding=padding,
                                   kernel_initializer=kernel_initializer,
                                   kernel_regularizer=kernel_regularizer,
                                   use_bias=False,
                                   name=f'{name}-SpInvCv-out')

    self._spa_avg = layers.AveragePooling2D(pool_size=kernel_size,
                                       strides=strides,
                                       padding=padding)
    self._spa_normed = layers.Lambda(
      lambda f_c: tf.scalar_mul(self._spa_expect, tf.divide(f_c[0], f_c[1])),
      name=f'{name}-SpInvCv-out-normed')
    self._spa_max_pool = layers.MaxPooling2D(pool_size=kernel_size,
                                             strides=strides,
                                             padding=padding,
                                             name=f'{name}-SpInvCv-out-sparse')

    if self.use_bias:
      self.bias = self.add_weight(
          name='bias',
          shape=(filters,),
          initializer=self.bias_initializer,
          regularizer=self.bias_regularizer,
          constraint=self.bias_constraint,
          trainable=True,
          dtype=self.dtype)
    else:
      self.bias = None

  def call(self, inputs, training=False):
    feature, sparse = inputs
    feature = self._spa_clean([feature, sparse])  # Ensure feature is sparse

    counts = self._spa_avg(sparse) * self._spa_expect + EPSILON # sparsity count

    outputs = self._spa_conv(feature, training=training)  # Conv: feature
    outputs = self._spa_normed([outputs, counts]) #  ( /count) * expected

    sparse_out = self._spa_max_pool(sparse) # Out sparse only if all of input is

    if self.use_bias:
      outputs = nn.bias_add(outputs, self.bias, data_format='NHWC')

    return outputs, sparse_out
