from keras.engine.topology import Layer


class AreaDropOutLayer(Layer):
	

	def __init__(self, upper_left, size,**kwargs):
		super(AreaDropOutLayer, self).__init__(**kwargs)
		self.upper_left = upper_left
		self.size = size

	def call(self, x, mask=None):
		#Loop through the images
		return x

		