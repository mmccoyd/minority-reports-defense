## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Model to encapsulate cnn model and run with various sparsity.
"""

from keras import Model
from tensorflow.keras.layers import Input, Activation
#import tensorflow as tf

import data
from lib.util.tensor import debug_call

def make_predgrid_model(
    cnn_sparse: Model,
    img_size: int = data.set_tinymnist.SHAPE[0],
    channels: int = data.set_tinymnist.SHAPE[2],
    num_labels: int = data.set_tinymnist.NUM_LABELS,
    ) -> Model:
  """Make model feeding sparsity obscures to cnn.

  Properties image_size, num_channels, num_labels are needed for Carlini attack.

  Inputs: image.
  """

  # Inputs placeholders
  place_image = Input(shape=(img_size, img_size, channels), name='image',)
  place_sparse = Input(shape=(img_size, img_size, 1), name='sparse',)

  # Wrapped CNN
  tensor_logit = cnn_sparse([place_image, place_sparse])


  model_soft = Model(inputs=[place_image, place_sparse],
                     outputs=Activation('softmax')(tensor_logit),
                     name='MakePredGridModel')

  # Set properties needed by Carlini attack.
  model_soft.image_size = img_size
  model_soft.num_channels = channels
  model_soft.num_labels = num_labels

  return model_soft


  # DEBUG = False
  # Debug logging of call I/O shapes
  #model_soft.call = debug_call(True)(model_soft.call)

  # from util.tensor import _d_print, debug_build, debug_call, debug_compute
  #  self.inputshape = (img_size, img_size, channels)

  #@debug_call(DEBUG)
  #def call(self, inputs, *args, **kwargs):
  #  """Debug wrap of call so we can log its I/O shapes."""
  #  return super(MakePredModel, self).call(inputs, *args, **kwargs)

  #def predict(self, data): # returns a function. returning a tensor...
  #  """Wrap model self(). Creating predictor function on that tensor data."""
  #  return self(data)
