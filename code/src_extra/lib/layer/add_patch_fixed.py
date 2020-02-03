## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Add patch(s) at fixed location to fixed image(s), that were pre-zeroed."""

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer
import tensorflow.keras.backend as K

from lib.util.tensor import _d_print, debug_build, debug_call, debug_compute

DEBUG = False

class AddPatchFixed(Layer):
  """Add a patch/sticker into a full base image at fixed location.

  Args:
    - base_image: batch of one image (1, row, col, chan) pre-zeroed for sticker
    - shift: tuple of (row, col) to shift sticker onto base image from top left

  # Example
  ```
    ten_full = AddPatchFixed()(sticker_placeholder)
    pred = FullModel()(ten_full)  -> prediction
  ```
  # TODO set full image and paste location
  """

  def __init__(self, base_image: np.ndarray, shift=(0, 0), **kwargs):
    """Pass args to parent."""
    super(AddPatchFixed, self).__init__(**kwargs)
    if DEBUG:
      print('AddPatchFixed __init__()')
    assert base_image.ndim == 4, base_image.ndim

    # How much to shift sticker over
    self.shift = tf.constant(np.array(shift), name='shift')

    # Save base image, as batch of one
    self.base_image = tf.constant(base_image,
                                  dtype=tf.float32, name='base-image')

    # Shapes we need
    self.out_shape = (None,) + base_image.shape[1:] #4D for compute_output_shape
    self.img_shape = tf.constant(# 3D to add to batch for sparse batch image(s)
      base_image.shape[1:], dtype=tf.int64, name='full-shape')

  @debug_build(DEBUG)
  def build(self, _dummy_input_shape):
    """Ignore input shape.""" # We have just to add debugging
    super(AddPatchFixed, self).build(_dummy_input_shape) # TODO assert not big

  @debug_call(DEBUG)
  def call(self, patch):
    """Sticks batch of patch image(s) onto base image."""
    # Get batch size
    batch_size = tf.slice(K.shape(patch), [0], [1])
    batch_size = tf.dtypes.cast(batch_size, dtype=tf.int64)

    # Fully specified output shape: batch size + base_image.shape[1:]
    out_shape = tf.concat([batch_size, self.img_shape], 0)

    # Expand patch(s) to out shape
    idx = tf.where(tf.not_equal(patch, 0))
    stick_on = tf.SparseTensor(idx, tf.gather_nd(patch, idx), out_shape)
    stick_on = tf.sparse.to_dense(stick_on)
    stick_on = tf.roll(stick_on, shift=self.shift, axis=(1, 2))

    # Stick patch(s) batch onto base_image batch
    return tf.add(stick_on, self.base_image)

  @debug_compute(DEBUG)
  def compute_output_shape(self, _dummy_input_shape):
    """Ignore input shape. Out shape is (None,) + base_image.shape[1:]."""
    return self.out_shape
