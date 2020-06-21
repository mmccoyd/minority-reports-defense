## Copyright (C) 2019, 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Sparsity invariant 2D convolution layer - as subclass of Layer."""

from typing import Tuple
from functools import reduce

import tensorflow as tf
import tensorflow.keras.layers as layers
from tensorflow.python.keras.utils import conv_utils
from tensorflow.python.keras.engine.input_spec import InputSpec
from tensorflow.python.keras import constraints
from tensorflow.python.keras import regularizers
from tensorflow.python.ops import nn

from lib.util.tensor import debug_compute, debug_build

EPSILON = 1e-7

DEBUG = True

class SpaConv2D(layers.Layer):
  """2D Convolution that accounts for sparse/missing data.

  Implementing the Sparse Convolution operation in Figure 2b of
  https://arxiv.org/abs/1708.06500. Plus scaling up as if none were sparse.

  Arguments: The same as Conv2D except:
  - data_format, dilation_rate, activation, kernel_constraint

  Implemented as subclass of Layer.
  """

  def __init__(self,
               filters: int,
               kernel_size: Tuple,
               strides = (1, 1),
               padding = 'valid',
               # (not: data_format, dilation_rate, activation)
               use_bias: bool = True,
               kernel_initializer='glorot_uniform',
               bias_initializer='zeros',
               kernel_regularizer=None,
               bias_regularizer=None,
               activity_regularizer=None,
               # (not: kernel constraint)
               bias_constraint=None,
               trainable=True,
               name=None,
               **kwargs):
    super(SpaConv2D, self).__init__(
      trainable=trainable,
      name=name,
      activity_regularizer=tf.keras.regularizers.get(activity_regularizer),
      **kwargs)

    if filters is not None and not isinstance(filters, int):
      filters = int(filters)
    self.filters = filters
    self.kernel_size = conv_utils.normalize_tuple(
        kernel_size, 2, 'kernel_size')
    self.strides = conv_utils.normalize_tuple(strides, 2, 'strides')
    self.padding = conv_utils.normalize_padding(padding)
    # (not data_format, dilation, activation)
    self.use_bias = use_bias
    self.kernel_initializer = tf.initializers.get(kernel_initializer)
    self.bias_initializer = tf.initializers.get(bias_initializer)
    self.kernel_regularizer = regularizers.get(kernel_regularizer)
    self.bias_regularizer = regularizers.get(bias_regularizer)
    # (not: kernel_constraint)
    self.bias_constraint = constraints.get(bias_constraint)
    self.input_spec = [InputSpec(shape=(None, None, None, None)),
                       InputSpec(shape=(None, None, None, 1))]

  def build(self, input_shape):
    del input_shape
    self._spa_expect = reduce(lambda x, y: x*y, self.kernel_size)

    # Layers
    self._spa_clean = layers.Multiply(name='CleanFeaturesIn')
    self._spa_conv = layers.Conv2D(self.filters, self.kernel_size,
                                   strides=self.strides,
                                   padding=self.padding,
                                   use_bias=False,  # we do bias after norm
                                   kernel_initializer=self.kernel_initializer,
                                   kernel_regularizer=self.kernel_regularizer,
                                   name='SpInvConv')
    self._spa_avg = layers.AveragePooling2D(pool_size=self.kernel_size,
                                            strides=self.strides,
                                            padding=self.padding,
                                            name='AvgNotSparse')

    self._spa_normed = layers.Lambda(
      lambda f_c: tf.scalar_mul(self._spa_expect, tf.divide(f_c[0], f_c[1])),
      name=f'NormFeaturesOut')

    self._spa_max_pool = layers.MaxPooling2D(pool_size=self.kernel_size,
                                             strides=self.strides,
                                             padding=self.padding,
                                             name='MaxPoolSparse')

    if self.use_bias:
      self.bias = self.add_weight(
          name='bias',
          shape=(self.filters,),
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

  def get_config(self):
    config = {
      'filters': self.filters,
      'kernel_size': self.kernel_size,
      'strides': self.strides,
      'padding': self.padding,
      'use_bias': self.use_bias,
      'kernel_initializer': tf.initializers.serialize(self.kernel_initializer),
      'bias_initializer': tf.initializers.serialize(self.bias_initializer),
      'kernel_regularizer': regularizers.serialize(self.kernel_regularizer),
      'bias_regularizer': regularizers.serialize(self.bias_regularizer),
      'bias_constraint': constraints.serialize(self.bias_constraint)
    }
    base_config = super(SpaConv2D, self).get_config()
    return dict(list(base_config.items()) + list(config.items()))
