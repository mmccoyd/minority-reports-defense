## Copyright (C) 2017, Won Park <wonpark@berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
This program creates a Layer that will whiteout a desired portion of the MNIST image.
"""

from keras.engine.topology import Layer

import layer_report
import numpy as np
import tensorflow as tf

class AreaDropOutLayer(Layer):
	
	def __init__(self, upper_left = (0,0), size = 0,**kwargs):
		super(AreaDropOutLayer, self).__init__(**kwargs)
		self.upper_left = upper_left
		self.size = size

		self._createMask()

	def _createMask(self):
		temp_mask = [] #Temporary array holder that will be stacked to create 3D array

		for i in range (28):
			temp = []
			if i >= self.upper_left[0] and i < self.upper_left[0] + self.size: 
				for j in range(28):
					if j>= self.upper_left[1] and j < self.upper_left[1] + self.size:
						temp.append(0)
					else:
						temp.append(1)
			else:
				for __ in range(28):
					temp.append(1)

			temp_mask.append(temp)
		
		temp_mask = np.vstack(temp_mask)
		temp_mask = np.dstack([temp_mask])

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
