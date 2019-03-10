## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Factory make needed models: cnn_logit, occluded_logit, soft_max.
"""

from typing import Tuple
import types

import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.layers import Input, Activation, Multiply, Lambda
from tensorflow.keras.models import Model

from layer.corner import CornerLayer
#from layer.sparse import SparseLayer
from layer.sparse_v2 import SparseLayerV2
from layer.ones import OnesLayer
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
                    occlude_size: int, #
                    place_image,
                    save_model: bool = True, # model_store arg
                    prune_off: bool = False, # stop use of sparse
                    ):
  """Models set for random sparsity."""
  if True:
  #with tf.device('/gpu:0'):
    # corner -> sparsity -> obscured image + sparsity -> cnn_logit -> softmax

    # CNN model
    cnn_logit = model_store.getblankmodel()
    model_store.plot_model(cnn_logit.inner_model, 'model_plot_blank_inner.png')
    model_store.plot_model(cnn_logit, 'model_plot_blank.png')

    # Random corners
    range_size = image_shape[0] - occlude_size + 1
    corner_ref = CornerLayer(sess, range_size)
    lay_corner = corner_ref(place_image)

    # Sparsity mask
    sparse_ref = SparseLayerV2(image_shape[:2] + (1,), occlude_size)
    lay_sparse = sparse_ref(lay_corner)
    _d_print(lay_sparse, 'lay_sparse')

    # Sparse image based on (possibly) sparse mask
    sparse_image = Multiply(name='sparse_image')([place_image, lay_sparse])
    _d_print(sparse_image, 'sparse_image')

    if prune_off:
      ones_tensor = OnesLayer(image_shape[:2] + (1,))(place_image)
      lay_logit = cnn_logit([place_image, ones_tensor])
    else:
      lay_logit = cnn_logit([sparse_image, lay_sparse])

    tf.summary.histogram("lay_logit", lay_logit) # add logit to tensorboard

    ###
    # Occluding model (this whole thing)
    occluding_model = Model(inputs=place_image, outputs=lay_logit)
    occluding_layer = occluding_model(place_image)
    model_store.plot_model(occluding_model, 'model_plot_occluding.png')

    # Add Carlini properties needed
    occluding_model.image_size = image_shape[0]
    occluding_model.num_channels = image_shape[-1]
    occluding_model.num_labels = num_labels

    # Add predict for Carlini
    occluding_model.predict = types.MethodType(predict, occluding_model)

    ###
    # Softmax model
    softmax_model = Model(
      inputs=place_image,
      outputs=Activation('softmax', name='softmax')(occluding_layer))
    model_store.plot_model(softmax_model, 'model_plot_softmax.png')

  if DEBUG: # Print model layer summaries
    print("\n\nModel CNN")
    cnn_logit.summary(line_length=120)
    print("\n\nModel Occluding", flush=True)
    occluding_model.summary(line_length=120)
    print("\n\nModel Softmax", flush=True)
    softmax_model.summary(line_length=120)
    print('\n\n', flush=True)

  return corner_ref, sparse_ref, cnn_logit, occluding_model, softmax_model
