## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Factory to make model wrapping CNN and feeding images and sparcity matrix.
"""

from typing import Tuple

import tensorflow as tf
from keras import backend as K
from keras.layers import Input, Activation, Multiply
from keras.models import Model

try: # import plot_model if not on server
  import pydot
  from keras.utils import plot_model
except ImportError: # otherwise define as no-op
  def plot_model(*args, **kwargs):
    pass

from layer.corner import CornerLayer
from layer.sparse import SparseLayer
from layer.true import TrueLayer
from model.util import confidence  # as logging metric in training
from util.tensor import _d_print, debug_build, debug_call, debug_compute

DEBUG = True


def predict(self, data_in): # returns a function. returning a tensor...
  """Wrap model self(). Creating predictor function on that tensor data."""
  return self(data_in)  # needed for carlini attack

def make_prog_model(sess,
                    model_store,
                    image_shape: Tuple,
                    num_labels: int,  # Carlini
                    sparse_size: int, #
                    place_image,
                    save_model: bool =True, # model_store arg
                    ):

  # corner -> sparsity -> obscured image + sparsity -> cnn_logit -> softmax
  cnn_logit = model_store.getblankmodel()
  plot_model(cnn_logit, to_file='model_plot_cnn.png', show_shapes=True)

  # Create random corners and sparsity mask
  lay_true = TrueLayer()(place_image)
  range_size = image_shape[0] - sparse_size + 1
  corner_ref = CornerLayer(sess, range_size)
  lay_corner = corner_ref(lay_true)
  sparse_ref = SparseLayer(sess, image_shape[:2] + (1,), sparse_size)
  lay_sparse = sparse_ref(lay_corner)
  _d_print(lay_sparse, 'lay_sparse')

  # Sparse image based on (possibly) sparse mask
  sparse_image = Multiply(name='sparse_image')([place_image, lay_sparse])
  _d_print(sparse_image, 'sparse_image')

  # CNN model
  lay_logit = cnn_logit([sparse_image, lay_sparse])
  tf.summary.histogram("lay_logit", lay_logit) # add logit to tensorboard


  # Program model
  model_soft = Model(inputs=place_image,
                     outputs=Activation('softmax', name='softmax')(lay_logit))

  # Add Carlini properties needed
  #model_soft.image_size = image_shape[0]
  #model_soft.num_channels = image_shape[-1]
  #model_soft.num_labels = num_labels

  # Add predict for Carlini
  model_soft.predict = predict

  return corner_ref, sparse_ref, cnn_logit, model_soft
