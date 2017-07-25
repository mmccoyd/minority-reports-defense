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

	# def build(self, input_shape):
	# 	super(AreaDropOutLayer, self).build(input_shape)

	def _createMask(self):
		temp_mask = []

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

	def setSize(self, size):
		self.size = size
		self._createMask()

	def setCorner(self, corner):
		self.upper_left = corner
		self._createMask()

	def call(self, input, mask=None):
		y =  tf.multiply(self.mask, input)
		return y
