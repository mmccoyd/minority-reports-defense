# Copyright 2015 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""2D sparsity invariant convolution layer - modded from Keras Conv2D.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from tensorflow.python.framework import tensor_shape
from tensorflow.python.keras import activations
from tensorflow.python.keras import constraints
from tensorflow.python.keras import initializers
from tensorflow.python.keras import regularizers
from tensorflow.python.keras.engine.base_layer import Layer
from tensorflow.python.keras.engine.input_spec import InputSpec
from tensorflow.python.keras.utils import conv_utils
from tensorflow.python.ops import nn
from tensorflow.python.ops import nn_ops

# Stole from tensorflow/python/keras/layers/convolutional.py from v1.13 - as v5
# Ported to changes for tensorflow v1.14  - still as v5
# Original, trimmed, imports above.

# Not our code, so:
# pylint: disable=bad-continuation
# pylint: disable=too-many-arguments, too-many-locals
# pylint: disable=too-many-instance-attributes, attribute-defined-outside-init
# pylint: disable=wrong-import-order

# Trimmed to just 2D, rank=2, dataformat='channels_last', eliminated base class.
# Converted to sparsity invariant convolution.

from functools import reduce
import operator # for mul

import tensorflow as tf
from tensorflow.keras.layers import MaxPooling2D
import tensorflow.keras.backend as K

from util.tensor import debug_build, debug_call, debug_compute

EPSILON = 1e-7
DEBUG = False

class SpaConv2D(Layer):
  """2D sparse convolution layer (e.g. spatial convolution over images).

  https://arxiv.org/abs/1708.06500, plus scaling up as if none were sparse.

  This layer creates a convolution kernel that is convolved
  (actually cross-correlated) with the layer input to produce a tensor of
  outputs. If `use_bias` is True (and a `bias_initializer` is provided),
  a bias vector is created and added to the outputs. Finally, if
  `activation` is not `None`, it is applied to the outputs as well.

  When using this layer as the first layer in a model,
  provide the keyword argument `input_shape`
  (tuple of integers, does not include the sample axis),
  e.g. `input_shape=(128, 128, 3)` for 128x128 RGB pictures
  in `data_format="channels_last"`.

  Arguments:
    filters: Integer, the dimensionality of the output space (i.e. the number
      of filters in the convolution).
    kernel_size: An integer or tuple/list of 2 integers, specifying the
      height and width of the 2D convolution window.
      Can be a single integer to specify the same value for
      all spatial dimensions.
    strides: An integer or tuple/list of 2 integers,
      specifying the strides of the convolution along the height and width.
      Can be a single integer to specify the same value for
      all spatial dimensions.
      Specifying any stride value != 1 is incompatible with specifying
      any `dilation_rate` value != 1.
    padding: one of `"valid"` or `"same"` (case-insensitive).
    dilation_rate: an integer or tuple/list of 2 integers, specifying
      the dilation rate to use for dilated convolution.
      Can be a single integer to specify the same value for
      all spatial dimensions.
      Currently, specifying any `dilation_rate` value != 1 is
      incompatible with specifying any stride value != 1.
    activation: Activation function. Set it to None to maintain a
      linear activation.
    use_bias: Boolean, whether the layer uses a bias.
    kernel_initializer: An initializer for the convolution kernel.
    bias_initializer: An initializer for the bias vector. If None, the default
      initializer will be used.
    kernel_regularizer: Optional regularizer for the convolution kernel.
    bias_regularizer: Optional regularizer for the bias vector.
    activity_regularizer: Optional regularizer function for the output.
    kernel_constraint: Optional projection function to be applied to the
        kernel after being updated by an `Optimizer` (e.g. used to implement
        norm constraints or value constraints for layer weights). The function
        must take as input the unprojected variable and must return the
        projected variable (which must have the same shape). Constraints are
        not safe to use when doing asynchronous distributed training.
    bias_constraint: Optional projection function to be applied to the
        bias after being updated by an `Optimizer`.
    trainable: Boolean, if `True` also add variables to the graph collection
      `GraphKeys.TRAINABLE_VARIABLES` (see `tf.Variable`).
    name: A string, the name of the layer.

  Input shape:
    4D tensor with shape:
    `(samples, rows, cols, channels)`.

  Output shape:
    4D tensor with shape:
    `(samples, new_rows, new_cols, filters)`
    `rows` and `cols` values might have changed due to padding.
  """

  def __init__(self,
               filters,
               kernel_size,
               strides=(1, 1),
               padding='valid',
               dilation_rate=(1, 1),
               activation=None,
               use_bias=True,
               kernel_initializer='glorot_uniform',
               bias_initializer='zeros',
               kernel_regularizer=None,
               bias_regularizer=None,
               activity_regularizer=None,
               kernel_constraint=None,
               bias_constraint=None,
               trainable=True,
               name=None,
               **kwargs):
    super(self.__class__, self).__init__(
        trainable=trainable,
        name=name,
        activity_regularizer=regularizers.get(activity_regularizer),
        **kwargs)
    self.filters = filters
    self.kernel_size = conv_utils.normalize_tuple(
        kernel_size, 2, 'kernel_size')
    self.strides = conv_utils.normalize_tuple(strides, 2, 'strides')
    self.padding = conv_utils.normalize_padding(padding)
    if self.padding == 'causal':
      raise ValueError('Causal padding is not supported.')
    self.dilation_rate = conv_utils.normalize_tuple(
        dilation_rate, 2, 'dilation_rate')
    self.activation = activations.get(activation)
    self.use_bias = use_bias
    self.kernel_initializer = initializers.get(kernel_initializer)
    self.bias_initializer = initializers.get(bias_initializer)
    self.kernel_regularizer = regularizers.get(kernel_regularizer)
    self.bias_regularizer = regularizers.get(bias_regularizer)
    self.kernel_constraint = constraints.get(kernel_constraint)
    self.bias_constraint = constraints.get(bias_constraint)
    self.input_spec = [InputSpec(ndim=4),  # feature   S R C channels
                       InputSpec(ndim=4)]  # sparsity  S R C 1
    # Epsilon to not divide by zero.
    self.sparse_epsilon = K.constant(EPSILON, name='sparse_epsilon')
    # Kernel expected inputs
    self.scale_kernel_expect = reduce(operator.mul, self.kernel_size)

  @debug_build(DEBUG)
  def build(self, input_shape):
    # Assert input_shape is list of length 2
    if (not isinstance(input_shape, (list, tuple))) and len(list) == 2:
      raise ValueError(
        'Input of [feature, sparse] expected to SparseInvConv layer.')

    # Split input_shape, convert to TensorShape
    input_shape_feature, input_shape_sparse = tuple(input_shape)
    input_shape_feature = tensor_shape.TensorShape(input_shape_feature)
    input_shape_sparse = tensor_shape.TensorShape(input_shape_sparse)

    channel_axis = -1

    # Check input shapes make sense
    if input_shape_feature.dims[channel_axis].value is None:
      raise ValueError('The channel dimension of the feature inputs '
                       'should be defined. Found `None`.')
    if input_shape_sparse.dims[channel_axis].value != 1:
      raise ValueError('The channel dimension of the sparse inputs '
                       'should be 1. Not ' +
                       str(input_shape_sparse.dims[channel_axis].value))
    # TODO assert dimensions are the same

    input_dim = int(input_shape_feature[channel_axis])

    # Kernels: feature and sparse
    kernel_shape_features = self.kernel_size + (input_dim, self.filters)
    self.kernel = self.add_weight(
        name='kernel',
        shape=kernel_shape_features,
        initializer=self.kernel_initializer,
        regularizer=self.kernel_regularizer,
        constraint=self.kernel_constraint,
        trainable=True,
        dtype=self.dtype)
    kernel_shape_sparse = self.kernel_size + (1, 1)
    self.kernel_sparse = self.add_weight(
        name='kernel_sparse',
        shape=kernel_shape_sparse,
        initializer=initializers.Ones(), # kernel counts sparsity
        trainable=False,
        dtype=self.dtype)

    # Bias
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

    # Input spec
    self.input_spec = [
      InputSpec(ndim=4, axes={channel_axis: input_dim}), # feature
      InputSpec(ndim=4, axes={channel_axis: 1}), #sparse
      ]

    # Conv Ops: feature and sparse
    op_padding = self.padding
    if not isinstance(op_padding, (list, tuple)):
      op_padding = op_padding.upper()
    self._convolution_op = nn_ops.Convolution(
        input_shape_feature,
        filter_shape=self.kernel.shape,
        dilation_rate=self.dilation_rate,
        strides=self.strides,
        padding=op_padding,
        data_format=conv_utils.convert_data_format('channels_last', 4))
    self._convolution_op_sparse = nn_ops.Convolution(
        input_shape_sparse,
        filter_shape=self.kernel_sparse.shape,
        dilation_rate=self.dilation_rate,
        strides=self.strides,
        padding=op_padding,
        data_format=conv_utils.convert_data_format('channels_last', 4))

    # Pool: sparse
    self._pool_sparse_layer = MaxPooling2D(pool_size=self.kernel_size,
                                           strides=self.strides,
                                           padding=self.padding,
                                           name='pool_sparse')

    self.built = True

  @debug_call(DEBUG)
  def call(self, inputs):  # pylint: disable=arguments-differ
    # Split inputs
    feature, sparse = tuple(inputs)

    # Conv: features present
    feature = tf.multiply(feature, sparse) # ensure 'missing' really are
    outputs = self._convolution_op(feature, self.kernel)

    # Conv: sparsity counts
    counts = self._convolution_op_sparse(sparse, self.kernel_sparse)
    counts = tf.add(counts, self.sparse_epsilon) # avoid divide by zero

    # Normalize by number of features present
    outputs = tf.divide(outputs, counts)  # Let this broadcast with filter=1?
    # Scale back up to as if all features present (a change from paper)
    outputs = tf.scalar_mul(self.scale_kernel_expect, outputs)

    # Sparse out
    sparse_out = self._pool_sparse_layer(sparse)

    if self.use_bias:
      outputs = nn.bias_add(outputs, self.bias, data_format='NHWC')

    if self.activation is not None:
      outputs = self.activation(outputs)

    return [outputs, sparse_out]

  @debug_compute(DEBUG)
  def compute_output_shape(self, input_shape):
    input_shape, _sparse_shape = tuple(input_shape)

    input_shape = tensor_shape.TensorShape(input_shape).as_list()
    space = input_shape[1:-1]
    new_space = []
    for i in range(len(space)):  # pylint: disable=consider-using-enumerate
      new_dim = conv_utils.conv_output_length(
          space[i],
          self.kernel_size[i],
          padding=self.padding,
          stride=self.strides[i],
          dilation=self.dilation_rate[i])
      new_space.append(new_dim)

    return [
      tensor_shape.TensorShape([input_shape[0]] + new_space + [self.filters]),
      tensor_shape.TensorShape([input_shape[0]] + new_space + [1])
    ]

  def get_config(self):
    config = {
        'filters': self.filters,
        'kernel_size': self.kernel_size,
        'strides': self.strides,
        'padding': self.padding,
        'dilation_rate': self.dilation_rate,
        'activation': activations.serialize(self.activation),
        'use_bias': self.use_bias,
        'kernel_initializer': initializers.serialize(self.kernel_initializer),
        'bias_initializer': initializers.serialize(self.bias_initializer),
        'kernel_regularizer': regularizers.serialize(self.kernel_regularizer),
        'bias_regularizer': regularizers.serialize(self.bias_regularizer),
        'activity_regularizer':
            regularizers.serialize(self.activity_regularizer),
        'kernel_constraint': constraints.serialize(self.kernel_constraint),
        'bias_constraint': constraints.serialize(self.bias_constraint)
    }
    base_config = super(self.__class__, self).get_config()
    return dict(list(base_config.items()) + list(config.items()))
