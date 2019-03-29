## Copyright (C) 2018, 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Factory make needed models: cnn_logit, occluded_logit, soft_max.
"""

DEBUG = True

import tensorflow as tf
from tensorflow.keras.layers import Activation
from tensorflow.keras.models import Model

def make_prog_model(model_store,
                    place_image,
                    place_sparse,
                    ):
  """Get logit and softmax models."""
  # Logit model
  cnn_logit = model_store.getblankmodel()
  model_store.plot_model(cnn_logit, 'model_plot_blank.png')

  # Logit layer
  lay_logit = cnn_logit([place_image, place_sparse])

  # Summary
  tf.summary.histogram("lay_logit", lay_logit) # add logit to tensorboard

  # Softmax model
  softmax_model = Model(
    inputs=[place_image, place_sparse],
    outputs=Activation('softmax', name='softmax')(lay_logit))

  # Summary
  model_store.plot_model(softmax_model, 'model_plot_softmax.png')

  if DEBUG: # Print model layer summaries
    print("\n\nModel CNN")
    cnn_logit.summary(line_length=120)
    print("\n\nModel Softmax", flush=True)
    softmax_model.summary(line_length=120)
    print('\n\n', flush=True)

  return cnn_logit, softmax_model
