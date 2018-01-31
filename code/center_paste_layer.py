## Copyright (C) 2017, Xinyu Liu <xinyuliu@berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.
"""
Carries out the essential part of Center Paste Attack,
replace the center area of an input image by the center area of a target image.
Auther: Jason Liu <xinyuliu@berkeley.edu>
"""
import numpy as np
import tensorflow as tf

from keras.engine.topology import Layer
from data import IM_SZ, INPUT_SHAPE


class CenterPasteLayer(Layer):
  """Pre-process input image to a model
     replacing center region of input image by center region of target image. """

  def __init__(self, target_image, center_size, **kwargs):
    """Pick a target image from training set. """
    self._target_image = target_image
    self._center_size = center_size
    # assume img is square with size of an even number.
    self._top_left = (int(IM_SZ/2)-int(self._center_size/2),
                      int(IM_SZ/2)-int(self._center_size/2))
    assert self._top_left[0] >= 0 and self._top_left[1] >= 0, (IM_SZ, self._center_size)

    # make masks for center paste attack.
    self._make_mask_zero()
    self._make_mask_one()
    self._make_target_center()

    super(CenterPasteLayer, self).__init__(**kwargs)

  def _make_mask_zero(self):
    """A (self.center_size x self.center_size) mask
       to zero out center area of the original image. """
    mask = np.ones(INPUT_SHAPE)
    mask[self._top_left[0] : self._top_left[0]+self._center_size,
         self._top_left[1] : self._top_left[1]+self._center_size,
         :] = 0

    # creates and saves tensor
    self._mask_zero = tf.constant(mask, dtype=tf.float32)

  def _make_mask_one(self):
    """A (self.center_size x self.center_size) mask to crop out center area of the target image. """
    mask = np.zeros(INPUT_SHAPE)
    mask[self._top_left[0] : self._top_left[0]+self._center_size,
         self._top_left[1] : self._top_left[1]+self._center_size,
         :] = 1

    # creates and saves tensor
    self._mask_one = tf.constant(mask, dtype=tf.float32)

  def _make_target_center(self):
    """The (self.center_size x self.center_size) center area of the self.target_image. """
    self._target_center = tf.multiply(self._target_image, self._mask_one)

  def call(self, input_img): # only use Keras or Tensorflow in call
    """For a input image, first zero out its center area then replace w/ self.target_center. """
    output = tf.multiply(input_img, self._mask_zero)
    output = tf.add(output, self._target_center)
    return output
