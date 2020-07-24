## Copyright (C) 2019, 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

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

"""2D sparsity invariant convolution layer - subclass of Conv2D. From TF2.2"""

import functools
import six

from typing import Tuple

import tensorflow as tf
from tensorflow.python.framework import tensor_shape
from tensorflow.python.keras import initializers
from tensorflow.python.keras import layers
from tensorflow.python.keras.engine.input_spec import InputSpec
from tensorflow.python.ops import nn
from tensorflow.python.keras.utils import conv_utils
from tensorflow.python.ops import nn_ops

from lib.util.tensor import debug_compute, debug_build, debug_call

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
    # SpaConv: Split the inputs into functional and sparce
    f_shape, s_shape = input_shape

    ###
    # Conv: Normal except with just the f_input, plus our input_spec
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

    # Conv: Tweek to just f_input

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
