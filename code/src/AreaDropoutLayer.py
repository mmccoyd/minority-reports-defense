## AreaDropoutLayer.py - Obscure part of [-0.5, 0.5] input by setting to 0
##
## Copyright (C) 2017, Won Park <wonpark@berkeley.edu>,
##                     Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Layer that obscures part of the input image by setting pixels to 0.
"""
from typing import Tuple

import numpy as np
import tensorflow as tf
from keras.engine.topology import Layer

from util_tensor import img_to_str, mask_to_str

DEBUG = False

class AreaDropOutLayer(Layer):
  """Layer to obscure part of its input."""

  def __init__(self, sess: tf.Session, img_shape: Tuple[int, int, int],
               upper_left=(0, 0), size: int = 0, **kwargs):
    """Save args, create tf.Variable self.mask"""
    super(AreaDropOutLayer, self).__init__(**kwargs)

    # Save args
    self.sess = sess
    self.img_shape = img_shape
    self.upper_left = upper_left
    self.size = size

    # Variable for mask
    self.mask = tf.Variable(np.ones(self.img_shape, dtype=np.float32),
                            trainable=False, name='obscure_mask')
    # Placeholder to mask
    self.assign_mask = tf.placeholder(np.float32, self.img_shape)

    self._update_mask()

  def _update_mask(self):
    """Update mask for new obscure area."""
    temp_mask = np.ones(self.img_shape, dtype=np.float32)
    temp_mask[self.upper_left[0]:self.upper_left[0] + self.size,
              self.upper_left[1]:self.upper_left[1] + self.size,
              :] = 0
    #temp_mask is now a 3D numpy array of shape: (28, 28, 1)

    # Update mask
    self.sess.run(tf.assign(self.mask, self.assign_mask),
                  {self.assign_mask: temp_mask})

  def set_size(self, size: int):
    """Set size for obscure area and update area"""
    self.size = size
    self._update_mask()

  def set_corner(self, corner: Tuple):
    """Set upper left corner for obscure area and update area.

    Corner is in format (row, column).
    """
    self.upper_left = corner
    self._update_mask()

  def call(self, inputs, **kwargs):
    if DEBUG: # print inputs and mask as strings
      inputs = tf.Print(inputs, [img_to_str(inputs)], 'Drop in    ',
                        first_n=300, summarize=10)
      inputs = tf.Print(inputs, [mask_to_str(self.mask)], 'Drop mask  ',
                        first_n=300, summarize=10)

    # Do masking
    output = tf.multiply(self.mask, inputs)

    if DEBUG: # print output as string
      output = tf.Print(output, [img_to_str(output)], 'Drop out   ',
                        first_n=300, summarize=10)

    return output
