## Copyright (C) 2017, Won Park <wonpark@berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
This program creates a Layer that will whiteout a desired portion of the MNIST image.
"""

import numpy as np
import tensorflow as tf
from keras.engine.topology import Layer

from data import INPUT_SHAPE
import layer_report

class AreaDropOutLayer(Layer):

	def __init__(self, upper_left = (0,0), size = 0,**kwargs):
		super(AreaDropOutLayer, self).__init__(**kwargs)
		self.upper_left = upper_left
		self.size = size

		self._createMask()

	def _createMask(self):
		temp_mask = np.ones(INPUT_SHAPE)
		temp_mask[self.upper_left[0]:self.upper_left[0]+self.size,
			  self.upper_left[1]:self.upper_left[1]+self.size,
			  0] = 0

		#temp_mask is now a 3D numpy array of shape: (28, 28, 1)

		#creates and saves tensor
		self.mask = tf.cast(tf.constant(temp_mask), tf.float32)

	#Sets size for dropout window and recreates window
	def setSize(self, size):
		self.size = size
		self._createMask()

	#Sets upper left corner for dropout window and recreates window
	def setCorner(self, corner):
		self.upper_left = corner
		self._createMask()

	def call(self, input, mask=None):
		y =  tf.multiply(self.mask, input)
		return y
