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

# Modified from the TensorFlow original.
# Modifications Copyright (C) 2020 Michael McCoyd.
# The modifications are under the same Apache License, Version 2.0;
# a copy is in the LICENSE-APACHE file in the root code directory.

"""Sparsity aware layers for client models: SpaConv2D, SpaDepthwiseConv2D."""

import functools
from typing import Tuple
import six

import tensorflow as tf
from tensorflow.python.framework import tensor_shape
from tensorflow.python.keras import backend
from tensorflow.python.keras import constraints
from tensorflow.python.keras import initializers
from tensorflow.python.keras import regularizers
from tensorflow.python.keras import layers
from tensorflow.python.keras.engine.input_spec import InputSpec
from tensorflow.python.ops import nn
from tensorflow.python.keras.utils import conv_utils, tf_utils
from tensorflow.python.ops import nn_ops

from lib.util.tensor import debug_compute, debug_build, debug_call

# Stole from from TF2.2
# Conv2D defined in: tensorflow/python/keras/layers/convolutional.py



EPSILON = 1e-7

DEBUG = False

class SpaConv2D(layers.Conv2D):
  """2D Convolution that accounts for sparse/missing data.

  Implementing the Sparse Convolution operation in Figure 2b of
  https://arxiv.org/abs/1708.06500. Plus scaling up as if none were sparse.

  Implemented as subclass of Conv2D to retain its weights layout
  so we can load pretrained model weights.
  We reimplement build, call and compute_output_shape.

  We enforce data_format 'channels_last'.
  """
  def __init__(self, *args, **kwargs):
    """After run parent, assert data_format and add sparse to input_spec."""
    super(SpaConv2D, self).__init__(*args, **kwargs)

    # Channels_last
    assert self.data_format == 'channels_last'

    # Override input spec
    self.input_spec = [InputSpec(shape=(None, None, None, None)),
                       InputSpec(shape=(None, None, None, 1))]

  @debug_build(DEBUG)
  def build(self, input_shape):
    """Like Conv2D but on features, not sparse. Then add SpaConv layers.

    Disable problematic channel update to input_spec.
    """
    # SpaConv: Split the inputs into functional and sparse
    f_shape, s_shape = input_shape

    ###
    # Conv: Normal except with just the f_shape, plus our input_spec
    f_shape = tensor_shape.TensorShape(f_shape)
    f_channel = self._get_input_channel(f_shape)
    if f_channel % self.groups != 0:
      raise ValueError(
          'The number of input channels must be evenly divisible by the number '
          'of groups. Received groups={}, but the input has {} channels '
          '(full input shape is {}).'.format(self.groups, f_channel,
                                             f_shape))
    kernel_shape = self.kernel_size + (f_channel // self.groups,
                                       self.filters)

    self.kernel = self.add_weight(
        name='kernel',
        shape=kernel_shape,
        initializer=self.kernel_initializer,
        regularizer=self.kernel_regularizer,
        constraint=self.kernel_constraint,
        trainable=True,
        dtype=self.dtype)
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

    # This causes error about input shape
    #channel_axis = self._get_channel_axis()
    #self.input_spec = [InputSpec(min_ndim=self.rank + 2,
    #                              axes={channel_axis: f_channel}),
    #                   InputSpec(shape=(None, None, None, 1),
    #                              axes={channel_axis: f_channel})]

    # Convert Keras formats to TF native formats.
    if self.padding == 'causal':
      tf_padding = 'VALID'  # Causal padding handled in `call`.
    elif isinstance(self.padding, six.string_types):
      tf_padding = self.padding.upper()
    else:
      tf_padding = self.padding
    tf_dilations = list(self.dilation_rate)
    tf_strides = list(self.strides)

    tf_op_name = self.__class__.__name__
    if tf_op_name == 'Conv1D':
      tf_op_name = 'conv1d'  # Backwards compat.

    self._convolution_op = functools.partial(
        nn_ops.convolution_v2,
        strides=tf_strides,
        padding=tf_padding,
        dilations=tf_dilations,
        data_format=self._tf_data_format,
        name=tf_op_name)

    ###
    # SpaConv: (none of which uses above build details)
    self._spa_expect = functools.reduce(lambda x, y: x*y, self.kernel_size)

    self._spa_clean = layers.Multiply(name='CleanFeaturesIn')
    # (parent conv)
    self._spa_avg = layers.AveragePooling2D(pool_size=self.kernel_size,
                                            strides=self.strides,
                                            padding=self.padding)

    self._spa_normed = layers.Lambda(
      lambda f_c: tf.scalar_mul(self._spa_expect, tf.divide(f_c[0], f_c[1])),
      name=f'NormFeaturesOut')

    self._spa_max_pool = layers.MaxPooling2D(pool_size=self.kernel_size,
                                             strides=self.strides,
                                             padding=self.padding,
                                             name='MaxPoolSparse')
    self.built = True

  #@debug_call(DEBUG)
  def call(self, inputs):
    """Largely same as Conv2D but on features, plus sparsity additions.

    Disable check input shape did not change.
    """
    # SpaConv: split inputs
    f_input, s_input = inputs

    # Conv: no causal padding
    assert not self._is_causal

    # SpaConv: clean input, get counts
    in_clean = self._spa_clean([f_input, s_input]) # Ensure feature is sparse
    counts = self._spa_avg(s_input) * self._spa_expect + EPSILON #sparsity count

    # Conv: Conv op, but on cleaned
    raw_out = self._convolution_op(in_clean, self.kernel)

    # SpaConv: Normalize. Maxpool sparse
    outputs = self._spa_normed([raw_out, counts]) #( /count) * expected
    sparse_out = self._spa_max_pool(s_input) #Out sparse only if all of input is

    # Conv: Bias, w/o 1D version
    if self.use_bias:
      output_rank = outputs.shape.rank
      # Handle multiple batch dimensions.
      if output_rank is not None and output_rank > 2 + self.rank:

        def _apply_fn(o):
          return nn.bias_add(o, self.bias, data_format=self._tf_data_format)

        outputs = nn_ops.squeeze_batch_dims(
            outputs, _apply_fn, inner_rank=self.rank + 1)
      else:
        outputs = nn.bias_add(
            outputs, self.bias, data_format=self._tf_data_format)

    # Conv: Activation the same
    if self.activation is not None:
      outputs = self.activation(outputs)

    # SpaConv: Two outputs
    return outputs, sparse_out


  @debug_compute(DEBUG)
  def compute_output_shape(self, input_shape):
    """Like Conv2D but on features, then use for sparsity with one channel."""
    # SpaConv: Split the inputs into functional and sparce
    f_shape, s_shape = input_shape
    assert self.data_format == 'channels_last'

    # Conv: but with f_shape
    f_shape = tensor_shape.TensorShape(f_shape).as_list()
    space = f_shape[1:-1]
    new_space = []
    for i in range(len(space)):
      new_dim = conv_utils.conv_output_length(
          space[i],
          self.kernel_size[i],
          padding=self.padding,
          stride=self.strides[i],
          dilation=self.dilation_rate[i])
      new_space.append(new_dim)

    # SpaConv: Add sparce
    f_shape = tensor_shape.TensorShape(f_shape).as_list()
    batch_rank = len(f_shape) - self.rank - 1
    return [
      tensor_shape.TensorShape(
        f_shape[:batch_rank]
        + self._spatial_output_shape(f_shape[batch_rank:-1])
        + [self.filters]),
      tensor_shape.TensorShape(
        f_shape[:batch_rank]
        + self._spatial_output_shape(f_shape[batch_rank:-1])
        + [1])]


class SpaDepthwiseConv2D(SpaConv2D):
  """Depthwise separable 2D convolution.

  Depthwise Separable convolutions consist of performing
  just the first step in a depthwise spatial convolution
  (which acts on each input channel separately).
  The `depth_multiplier` argument controls how many
  output channels are generated per input channel in the depthwise step.

  Arguments:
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
    padding: one of `'valid'` or `'same'` (case-insensitive).
    depth_multiplier: The number of depthwise convolution output channels
      for each input channel.
      The total number of depthwise convolution output
      channels will be equal to `filters_in * depth_multiplier`.
    data_format: A string,
      one of `channels_last` (default) or `channels_first`.
      The ordering of the dimensions in the inputs.
      `channels_last` corresponds to inputs with shape
      `(batch_size, height, width, channels)` while `channels_first`
      corresponds to inputs with shape
      `(batch_size, channels, height, width)`.
      It defaults to the `image_data_format` value found in your
      Keras config file at `~/.keras/keras.json`.
      If you never set it, then it will be 'channels_last'.
    dilation_rate: An integer or tuple/list of 2 integers, specifying
      the dilation rate to use for dilated convolution.
      Currently, specifying any `dilation_rate` value != 1 is
      incompatible with specifying any `strides` value != 1.
    activation: Activation function to use.
      If you don't specify anything, no activation is applied (
      see `keras.activations`).
    use_bias: Boolean, whether the layer uses a bias vector.
    depthwise_initializer: Initializer for the depthwise kernel matrix (
      see `keras.initializers`).
    bias_initializer: Initializer for the bias vector (
      see `keras.initializers`).
    depthwise_regularizer: Regularizer function applied to
      the depthwise kernel matrix (see `keras.regularizers`).
    bias_regularizer: Regularizer function applied to the bias vector (
      see `keras.regularizers`).
    activity_regularizer: Regularizer function applied to
      the output of the layer (its 'activation') (
      see `keras.regularizers`).
    depthwise_constraint: Constraint function applied to
      the depthwise kernel matrix (
      see `keras.constraints`).
    bias_constraint: Constraint function applied to the bias vector (
      see `keras.constraints`).

  Input shape:
    4D tensor with shape:
    `[batch_size, channels, rows, cols]` if data_format='channels_first'
    or 4D tensor with shape:
    `[batch_size, rows, cols, channels]` if data_format='channels_last'.

  Output shape:
    4D tensor with shape:
    `[batch_size, filters, new_rows, new_cols]` if data_format='channels_first'
    or 4D tensor with shape:
    `[batch_size, new_rows, new_cols, filters]` if data_format='channels_last'.
    `rows` and `cols` values might have changed due to padding.

  Returns:
    A tensor of rank 4 representing
    `activation(depthwiseconv2d(inputs, kernel) + bias)`.

  Raises:
    ValueError: if `padding` is "causal".
    ValueError: when both `strides` > 1 and `dilation_rate` > 1.
  """

  def __init__(self,
               kernel_size,
               strides=(1, 1),
               padding='valid',
               depth_multiplier=1,
               data_format=None,
               dilation_rate=(1, 1),
               activation=None,
               use_bias=True,
               depthwise_initializer='glorot_uniform',
               bias_initializer='zeros',
               depthwise_regularizer=None,
               bias_regularizer=None,
               activity_regularizer=None,
               depthwise_constraint=None,
               bias_constraint=None,
               **kwargs):
    super(SpaDepthwiseConv2D, self).__init__(
        filters=None,
        kernel_size=kernel_size,
        strides=strides,
        padding=padding,
        data_format=data_format,
        dilation_rate=dilation_rate,
        activation=activation,
        use_bias=use_bias,
        bias_regularizer=bias_regularizer,
        activity_regularizer=activity_regularizer,
        bias_constraint=bias_constraint,
        **kwargs)
    self.depth_multiplier = depth_multiplier
    self.depthwise_initializer = initializers.get(depthwise_initializer)
    self.depthwise_regularizer = regularizers.get(depthwise_regularizer)
    self.depthwise_constraint = constraints.get(depthwise_constraint)
    self.bias_initializer = initializers.get(bias_initializer)

  @debug_build(DEBUG)
  def build(self, input_shape):
    """Like Conv2D but on features, not sparse. Then add SpaConv layers.
    """
    # SpaConv: Split the inputs into functional and sparse
    f_shape, s_shape = input_shape

    ###
    # Conv: Normal but with f_shape not input_shape, plus our input_spec
    if len(f_shape) < 4:
      raise ValueError('Inputs to `SpaDepthwiseConv2D` should have rank 4. '
                       'Received input shape:', str(input_shape))
    f_shape = tensor_shape.TensorShape(f_shape)
    channel_axis = self._get_channel_axis()
    if f_shape.dims[channel_axis].value is None:
      raise ValueError('The channel dimension of the inputs to '
                       '`DepthwiseConv2D` '
                       'should be defined. Found `None`.')
    f_dim = int(f_shape[channel_axis])
    depthwise_kernel_shape = (self.kernel_size[0],
                              self.kernel_size[1],
                              f_dim,
                              self.depth_multiplier)

    self.depthwise_kernel = self.add_weight(
        shape=depthwise_kernel_shape,
        initializer=self.depthwise_initializer,
        name='depthwise_kernel',
        regularizer=self.depthwise_regularizer,
        constraint=self.depthwise_constraint)

    if self.use_bias:
      self.bias = self.add_weight(shape=(f_dim * self.depth_multiplier,),
                                  initializer=self.bias_initializer,
                                  name='bias',
                                  regularizer=self.bias_regularizer,
                                  constraint=self.bias_constraint)
    else:
      self.bias = None
    ## Set input spec.
    #self.input_spec = InputSpec(ndim=4, axes={channel_axis: input_dim})


    ###
    # SpaConv: (none of which uses above build details)
    self._spa_expect = functools.reduce(lambda x, y: x*y, self.kernel_size)

    self._spa_clean = layers.Multiply(name='CleanFeaturesIn')
    # (parent conv)
    self._spa_avg = layers.AveragePooling2D(pool_size=self.kernel_size,
                                            strides=self.strides,
                                            padding=self.padding)

    self._spa_normed = layers.Lambda(
      lambda f_c: tf.scalar_mul(self._spa_expect, tf.divide(f_c[0], f_c[1])),
      name=f'NormFeaturesOut')

    self._spa_max_pool = layers.MaxPooling2D(pool_size=self.kernel_size,
                                             strides=self.strides,
                                             padding=self.padding,
                                             name='MaxPoolSparse')
    self.built = True

  #@debug_call(DEBUG)
  def call(self, inputs):
    # SpaConv: split inputs
    f_input, s_input = inputs

    # SpaConv: clean input, get counts
    in_clean = self._spa_clean([f_input, s_input]) # Ensure feature is sparse
    counts = self._spa_avg(s_input) * self._spa_expect + EPSILON #sparsity count

    # Conv: Conv op, but on cleaned
    raw_out = backend.depthwise_conv2d(
        in_clean,
        self.depthwise_kernel,
        strides=self.strides,
        padding=self.padding,
        dilation_rate=self.dilation_rate,
        data_format=self.data_format)

    # SpaConv: Normalize. Maxpool sparse
    outputs = self._spa_normed([raw_out, counts]) #( /count) * expected
    sparse_out = self._spa_max_pool(s_input) #Out sparse only if all of input is

    # Conv: Same for Bias and Activation
    if self.use_bias:
      outputs = backend.bias_add(
          outputs,
          self.bias,
          data_format=self.data_format)
    if self.activation is not None:
      outputs = self.activation(outputs)

    # SpaConv: Two outputs
    return outputs, sparse_out

  @tf_utils.shape_type_conversion
  @debug_compute(DEBUG)
  def compute_output_shape(self, input_shape):
    # SpaConv: Split the inputs into functional and sparse
    f_shape, s_shape = input_shape

    # Conv: Same, but on f_shape
    if self.data_format == 'channels_first':
      rows = f_shape[2]
      cols = f_shape[3]
      out_filters = f_shape[1] * self.depth_multiplier
    elif self.data_format == 'channels_last':
      rows = f_shape[1]
      cols = f_shape[2]
      out_filters = f_shape[3] * self.depth_multiplier

    rows = conv_utils.conv_output_length(rows, self.kernel_size[0],
                                         self.padding,
                                         self.strides[0],
                                         self.dilation_rate[0])
    cols = conv_utils.conv_output_length(cols, self.kernel_size[1],
                                         self.padding,
                                         self.strides[1],
                                         self.dilation_rate[1])
    # SpaConv: return sparse shape as well
    if self.data_format == 'channels_first':
      return [(f_shape[0], out_filters, rows, cols),
              (f_shape[0], 1, rows, cols)]
    elif self.data_format == 'channels_last':
      return [(f_shape[0], rows, cols, out_filters),
              (f_shape[0], rows, cols, 1)]

  def get_config(self):
    config = super(SpaDepthwiseConv2D, self).get_config()
    config.pop('filters')
    config.pop('kernel_initializer')
    config.pop('kernel_regularizer')
    config.pop('kernel_constraint')
    config['depth_multiplier'] = self.depth_multiplier
    config['depthwise_initializer'] = initializers.serialize(
        self.depthwise_initializer)
    config['depthwise_regularizer'] = regularizers.serialize(
        self.depthwise_regularizer)
    config['depthwise_constraint'] = constraints.serialize(
        self.depthwise_constraint)
    return config
