"""
Carries out the essential part of Center Paste Attack, spoof the center area of an input image.
Auther: Jason Liu <xinyuliu@berkeley.edu>
"""
import numpy as np
import tensorflow as tf

from keras import backend as K
from keras.engine.topology import Layer
from data import IM_SZ, IM_C, INPUT_SHAPE, PARTS, NUM_LABELS # 28, 1, (28,28,1), ['train','valid'], 10


class CenterPasteLayer(Layer):

    def __init__(self, x, y, target_label, center_size, **kwargs):
        """Pick a target image from training set. """
        self._target_label = target_label
        self._center_size = center_size
        # assume img is square with size of an even number.
        self._top_left = ( int(IM_SZ/2)-int(self._center_size/2), int(IM_SZ/2)-int(self._center_size/2) )
        assert self._top_left[0] >= 0 and self._top_left[1] >= 0, (IM_SZ, self._center_size)

        # pick a random target image from training set based on self._target_label.
        perm = np.random.permutation(y.size)
        x = x[perm]
        y = y[perm]
        self._target_image = x[np.where(y == self._target_label)][0]

        # make masks for center paste attack.
        self._make_mask_zero()
        self._make_mask_one()
        self._make_target_center()

        super(CenterPasteLayer, self).__init__(**kwargs)

    def _make_mask_zero(self):
        """A (self.center_size x self.center_size) mask to zero out center area of the original image. """
        mask = np.ones(INPUT_SHAPE)

        for i in range(self._center_size):
            for j in range(self._center_size):
                x = self._top_left[0] + i
                y = self._top_left[1] + j
                mask[x][y][0] = 0

        self._mask_zero = tf.constant(mask, dtype=tf.float32)

    def _make_mask_one(self):
        """A (self.center_size x self.center_size) mask to crop out center area of the target image. """
        mask = np.zeros(INPUT_SHAPE)

        for i in range(self._center_size):
            for j in range(self._center_size):
                x = self._top_left[0] + i
                y = self._top_left[1] + j
                mask[x][y][0] = 1

        self._mask_one = tf.constant(mask, dtype=tf.float32)

    def _make_target_center(self):
        """The (self.center_size x self.center_size) center area of the self.target_image. """
        self._target_center = tf.multiply(self._target_image, self._mask_one)

    def call(self, input): # only use Keras or Tensorflow in call
        """For a input image, first zero out its center area then replace w/ self.target_center. """
        output = tf.multiply(input, self._mask_zero)
        output = tf.add(output, self._target_center)
        return output 
