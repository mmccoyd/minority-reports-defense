# MIT License
#
# Copyright (c) 2017 Torben Peters
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
Sparcity Invariant CNN layer

Original implementatation by Torben Peters
 of Sparsity Invariant CNNs, arXiv preprint arXiv:1708.06500 (2017),
 as a function. Torben's code at:
 https://github.com/PeterTor/sparse_convolution/blob/master/sparse.py
"""

import tensorflow as tf
from keras.engine.topology import Layer
import keras.layers

class SparsityInvConv2D(Layer):
  """Layer implementing arXiv:1708.06500

  takes two part input consisting of features and sparsity
  returns two part output consisting of features and sparsity

  version 1: replica of keras conv2D, with no sparcity input nor output

  Custom Layer primer:
    https://keras.io/layers/writing-your-own-keras-layers/
    keras/core.py has simple layers based on Layer. Most just define:
    __init__(self, foo, **kwargs)  loads and saves
    call(self, inputs):        return self.activation(inputs)
    get_config(self):
    compute_output_shape(self, input_shape):

  # Arguments  (mirror conv2D's)
      filters: Integer, the dimensionality of the output space
          (i.e. the number of output filters in the convolution).
      kernel_size: An integer or tuple/list of a single integer,
          specifying the length of the 1D convolution window.

  # Input shape
      Arbitrary. Use the keyword argument `input_shape`
      (tuple of integers, does not include the samples axis)
      when using this layer as the first layer in a model.

      a list/tuple of [data, mask]

  # Output shape
      Same as conv2D on data inputs.

      a list/tuple of [data, mask]

  # Examples
  ```python
      # Foo
      foo
  ```
  """
  def __init__(self, filters, kernel_size, **kwargs): # mirroring Conv2D
    """Create conv2D for data."""
    super().__init__(**kwargs)
    self.feature = keras.layers.Conv2D(filters, kernel_size,
                                       trainable=True, use_bias=False, **kwargs)
    self.mask = keras.layers.Conv2D(filters, kernel_size,
                                    trainable=False, use_bias=False, **kwargs)

  def call(self, inputs): # mirroring Conv2D
    """Return convolution."""
    return self.data.call(inputs)

  def compute_output_shape(self, input_shape):
      return self.features.compute_output_shape(input_shape)

  def get_config(self):
    config = {'filters': self.data.filters}
    base_config = super().get_config()
    return dict(list(base_config.items()) + list(config.items()))

def sparse_conv(tensor, binary_mask=None, filters=32,
                kernel_size=3, strides=2, l2_scale=0.0):
  """
  Arguments
   tensor: Tensor input.
   binary_mask: Tensor, a mask with the same size as tensor, channel size = 1
   filters: Integer, the dimensionality of the output space (i.e. the number
      of filters in the convolution).
   kernel_size: An integer or tuple/list of 2 integers, specifying the
      height and width of the 2D convolution window.
   strides: An integer or tuple/list of 2 integers,
      specifying the strides of the convolution along the height and width.
   l2_scale: float, A scalar multiplier Tensor. 0.0 disables the regularizer.


  Returns:
    Output tensor, binary mask.
  """
  # pylint: disable=invalid-name, too-many-arguments, too-many-locals
  if binary_mask is None: #first layer has no binary mask
    b, _h, _w, c = tensor.get_shape()
    channels = tf.split(tensor, c, axis=3)
    #assume that if one channel has no information,
    # all channels have no information
    binary_mask = tf.where(tf.equal(channels[0], 0),
                           tf.zeros_like(channels[0]),
                           tf.ones_like(channels[0]))
    #mask should only have the size of (B, H, W, 1)

  features = tf.multiply(tensor, binary_mask)
  features = tf.layers.conv2d(
    features,
    filters=filters,
    kernel_size=kernel_size,
    strides=(strides, strides),
    trainable=True,
    use_bias=False,
    padding="same",
    kernel_regularizer=tf.contrib.layers.l2_regularizer(scale=l2_scale))
  norm = tf.layers.conv2d(
    binary_mask,
    filters=filters,
    kernel_size=kernel_size,
    strides=(strides, strides),
    kernel_initializer=tf.ones_initializer(),
    trainable=False,
    use_bias=False,
    padding="same")
  norm = tf.where(tf.equal(norm, 0), tf.zeros_like(norm), tf.reciprocal(norm))
  _, _, _, bias_size = norm.get_shape()

  b = tf.Variable(tf.constant(0.0, shape=[bias_size]), trainable=True)
  feature = tf.multiply(features, norm)+b
  mask = tf.layers.max_pooling2d(
    binary_mask,
    strides=strides,
    pool_size=3,
    padding="same")

  return feature, mask


def main():
  """Test code."""
  image = tf.placeholder(tf.float32, shape=[None, 64, 64, 2],
                         name="input_image")
  b_mask = tf.placeholder(tf.float32, shape=[None, 64, 64, 1],
                          name="binary_mask")
  features, b_mask = sparse_conv(image)
  features, b_mask = sparse_conv(features, binary_mask=b_mask)

  sess = tf.Session()
  sess.run(tf.global_variables_initializer())

if __name__ == '__main__':
  main()
