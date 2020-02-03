## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Paste PATCH into IMAGE at ROW, COL."""

import numpy as np
from pandas import DataFrame # for debug
import tensorflow as tf
from tensorflow.keras.layers import Layer
from tensorflow.compat.v1 import assert_integer, assert_type, gather_nd

from lib.util.tensor import debug_build, debug_call, debug_compute
from data.util import mask_array

DEBUG = False

class PastePatch(Layer):
  """Paste PATCHES into IMAGES at ROWS, COLS. Replaces existing pixels.

  # Arguments:
  None.

  # Inputs:
  [patches, images, rows, cols]
  - patches: Square fixed size patches to place (samples, size, size, channels).
  - images: (samples, rows, cols, channels). Same type as patches.
  - rows: Row to place patch. 0 is top. (samples) integer type.
  - cols: Column to place patch. 0 is left. (samples) integer type.

  # Outputs:
  patched_images - same shape as input images

  # Example:
  ```
    ten_full = Pasteatch()([patches, images, rows, cols])
    pred = FullModel()(ten_full)  -> prediction
  ```
  """
  @debug_build(DEBUG)
  def build(self, input_shape):
    """Store patch and image dimensions."""  # TODO sanity check inputs
    # pylint: disable=attribute-defined-outside-init
    assert isinstance(input_shape, list), 'Expect [patches, images, rows, cols]'
    self.patches_dimen, self.imgs_dimen = input_shape[:2]

    self.masks = mask_array(self.imgs_dimen[1:3] + (1,),
                            self.patches_dimen[1], np.bool)
    if DEBUG:
      print('PastePatch mask shape', self.masks.shape)
      print('PastePatch a mask \n', DataFrame(self.masks[0, 0, :, :, 0]))
    super(PastePatch, self).build(input_shape)

  @debug_call(DEBUG)
  def call(self, inputs):
    """Stick batch of PATCHES onto IMAGES at ROWS and COLS.

    Input: [patches, images, rows, cols]
    """
    # Split inputs apart and sanity check
    assert isinstance(inputs, list), 'Expect [patches, images, rows, cols]'
    patches, images, rows, cols = inputs
    assert_integer(rows, 'Rows to shift needs to be integer.')
    assert_integer(cols, 'Cols to shift needs to be integer.')
    assert_type(patches, images.dtype, 'Need patches and images same type.')

    # Shift patches onto blank images
    height, width = self.imgs_dimen[1:3]
    stick_on = tf.map_fn(
      lambda x: tf.image.pad_to_bounding_box(x[0], x[1], x[2], height, width),
      [patches, rows, cols],
      dtype=patches.dtype)
    if DEBUG:
      print('stick ons')
      #for item in stick_on.numpy():
      #  print(DataFrame(item[:, :, 0]))

    # Gather needed masks
    indices = tf.stack([rows, cols], axis=-1)
    if DEBUG:
      print('indices', indices)
    masks_need = gather_nd(self.masks, indices)
    #if DEBUG:
    #  for item in masks_need.numpy().astype(np.uint):
    #    print(DataFrame(item[:, :, 0]))

    # Stick patches onto images
    return tf.add(stick_on,
                  images * tf.dtypes.cast(masks_need, dtype=tf.float32))

  @debug_compute(DEBUG)
  def compute_output_shape(self, input_shape):
    """Out shape is images shape."""
    # pylint: disable=no-self-use
    assert isinstance(input_shape, list), 'Expect [patches, images, rows, cols]'
    return input_shape[1]
