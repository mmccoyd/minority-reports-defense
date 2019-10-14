## Copyright (C) 2017, 2018 Won Park <wonpark@berkeley.edu>,
##                          Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Layer obscures part of the image, set in python.
"""

from typing import Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer

from lib.util.tensor import img_to_str, mask_to_str

DEBUG = False

class ObscureLayer(Layer):
  """Layer obscures all images with a fixed obscure area to zero in output.

  Obscure is set in python, between tensor runs.

  Sets pixels, [-0.5, 0.5], to 0.
  Static variable mask: 1 = present, 0 = obscured -> result image.
  """

  def __init__(self, sess: tf.Session, img_shape: Tuple[int, int, int],
               mask_upper_left=(0, 0), mask_size: int = 0, **kwargs):
    """Save args, create tf.Variable self.var_mask"""
    super().__init__(**kwargs)

    # Save args
    self.sess = sess  # to update variable
    self.img_shape = img_shape
    self.mask_upper_left = mask_upper_left
    self.mask_size = mask_size

    # Variable mask to multiplied by image
    self.var_mask = tf.Variable(np.ones(self.img_shape, dtype=np.float32),
                                trainable=False, name='obscure_mask')
    # Placeholder to update the variable mask
    self.assign_mask = tf.placeholder(np.float32, self.img_shape)

    self._update_mask()

  def _update_mask(self):
    """Update mask for new obscure area."""
    temp_mask = np.ones(self.img_shape, dtype=np.float32)
    temp_mask[self.mask_upper_left[0]:self.mask_upper_left[0] + self.mask_size,
              self.mask_upper_left[1]:self.mask_upper_left[1] + self.mask_size,
              :] = 0
    #temp_mask is now a 3D numpy array of shape: (28, 28, 1)

    # Update mask variable
    self.sess.run(tf.assign(self.var_mask, self.assign_mask),
                  {self.assign_mask: temp_mask})

  def set_mask_size(self, mask_size: int):
    """Set mask_size for obscure area and update area"""
    self.mask_size = mask_size
    self._update_mask()

  def set_mask_corner(self, corner: Tuple):
    """Set mask upper left corner (row, column) of obscure area, update mask."""
    self.mask_upper_left = corner
    self._update_mask()

  def call(self, inputs, **kwargs):
    if DEBUG: # print inputs and mask as strings
      inputs = tf.Print(inputs, [img_to_str(inputs)], 'Drop in    ',
                        first_n=300, summarize=10)
      inputs = tf.Print(inputs, [mask_to_str(self.var_mask)], 'Drop mask  ',
                        first_n=300, summarize=10)

    # Do masking
    output = tf.multiply(self.var_mask, inputs)

    if DEBUG: # print output as string
      output = tf.Print(output, [img_to_str(output)], 'Drop out   ',
                        first_n=300, summarize=10)

    return output
