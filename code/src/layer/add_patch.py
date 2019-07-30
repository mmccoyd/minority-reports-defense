## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Layer adds input patch image into fixed base image at fixed location."""

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer

from util.tensor import _d_print, debug_build, debug_call, debug_compute

DEBUG = False

class AddPatchLayer(Layer):
  """Adds a patch/sticker into a full base image at fixed location.

  # Example
  ```
    ten_full = AddPatchLayer()(sticker_placeholder)
    pred = FullModel()(ten_full)  -> prediction
  ```
  # TODO set full image and paste location
  """
  def __init__(self, full_shape, base_image: np.ndarray, shift=(0, 0),
               **kwargs):
    """Pass args to parent."""
    super(AddPatchLayer, self).__init__(**kwargs)
    if DEBUG:
      print('AddPatchLayer __init__()')
    self.full_shape = (1,) + full_shape
    self.base_image = tf.constant(base_image[np.newaxis],
                                  dtype=tf.float32, name='base-image')
    self.shift = tf.constant(np.array(shift), name='shift')

  @debug_build(DEBUG)
  def build(self, _dummy_input_shape):
    """Ignore input shape."""
    pass # TODO assert not to big

  @debug_call(DEBUG)
  def call(self, inputs):
    idx = tf.where(tf.not_equal(inputs, 0))
    patch = tf.SparseTensor(idx, tf.gather_nd(inputs, idx), self.full_shape)
    patch = tf.sparse.to_dense(patch)
    patch = tf.roll(patch, shift=self.shift, axis=[1, 2])
    return tf.add(patch, self.base_image)

  @debug_compute(DEBUG)
  def compute_output_shape(self, _dummy_input_shape):
    """Ignore input shape, result shape should be tensor of full_shape."""
    return self.full_shape

  def get_config(self):
    config = {'full_shape': self.full_shape}
    base_config = super(AddPatchLayer, self).get_config()
    return dict(list(base_config.items()) + list(config.items()))
