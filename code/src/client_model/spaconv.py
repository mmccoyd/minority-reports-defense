## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""2D sparsity invariant convolution layer - built of inner layers."""

from typing import Tuple
from functools import reduce

import tensorflow as tf
from tensorflow.python.keras import initializers
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Multiply, Lambda
from tensorflow.python.keras.utils import conv_utils

EPSILON = 1e-7

class SpaConv2D(tf.keras.layers.Layer):
  """2D Convolution that accounts for sparse/missing data.

  https://arxiv.org/abs/1708.06500, plus scaling up as if none were sparse.

  Arguments:
    filters: Integer, the dimensionality of the output space (i.e. the number
      of filters in the convolution).
    kernel_size: An integer or tuple/list of 2 integers, specifying the
      height and width of the 2D convolution window.
      Can be a single integer to specify the same value for
      all spatial dimensions.
    use_bias: Boolean, must be False, whether the layer uses a bias.
  """
  def __init__(self,
               filters: int,
               kernel_size: Tuple,
               strides = (1, 1),
               padding = 'valid',
               use_bias: bool = False,
               kernel_initializer='glorot_uniform',
               kernel_regularizer=None,
               **kwargs):
    """Create layers used."""
    assert use_bias == False
    super(SpaConv2D, self).__init__(**kwargs)
    name = kwargs['name']
    del use_bias

    # Normalize inputs
    kernel_size = conv_utils.normalize_tuple(kernel_size, 2, 'kernel_size')
    strides = conv_utils.normalize_tuple(strides, 2, 'strides')
    padding = conv_utils.normalize_padding(padding)

    expected = reduce(lambda x, y: x*y, kernel_size)

    # Layers
    self.mult = Multiply(name=f'{name}-SpInvCv-in-feat')
    self.feature_conv = Conv2D(filters, kernel_size,
                               strides=strides,
                               padding=padding,
                               kernel_initializer=kernel_initializer,
                               kernel_regularizer=kernel_regularizer,
                               use_bias=False,
                               name=f'{name}-SpInvCv-out')
    self.counts = Conv2D(1, kernel_size,
                         strides=strides,
                         padding=padding,
                         use_bias=True,
                         kernel_initializer=initializers.Ones(),
                         bias_initializer=initializers.Constant(EPSILON),
                         trainable=False,
                         name=f'{name}-SpInvCv-counts')
    self.normed = Lambda(
      lambda f_c: tf.scalar_mul(expected, tf.divide(f_c[0], f_c[1])),
      name=f'{name}-SpInvCv-out-normed')
    self.max_pool = MaxPooling2D(pool_size=kernel_size,
                                 strides=strides,
                                 padding=padding,
                                 name=f'{name}-SpInvCv-out-sparse')

  def call(self, inputs):
    feature, sparse = inputs
    feature = self.mult([feature, sparse])  # Ensure feature is really sparse
    counts = self.counts(sparse)      # Conv: sparsity counts

    outputs = self.feature_conv(feature)  # Conv: feature
    outputs = self.normed([outputs, counts]) #  ( /count) * expected

    sparse_out = self.max_pool(sparse) # Output sparse only if all of input is

    return outputs, sparse_out
