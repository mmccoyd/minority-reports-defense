## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Exercise model store creation and model retrieval."""

import os

import numpy as np
import scipy
import tensorflow as tf
from tensorflow.keras.layers import Input

from config import cfg

import data2
import model
#import model.model2_mnist

BATCH_SIZE=64
IMAGE_SIZE = (28, 28, 1)

def describe_model(model_):
  """Print stuff about model."""
  in_spec = model_.input_spec
  print('spec type', type(in_spec))
  print('Model in spec', in_spec.__repr__())

  in_lay = model_.layers[0]
  print('in lay:', in_lay)
  print('in shape:', in_lay.input_shape)

  #model_store.plot_model(blank_model, 'blank_model_restore.png')
  print()
  print()

def _check_predict(model_):
  image = np.zeros(IMAGE_SIZE)
  sparse = np.ones(IMAGE_SIZE)
  logits = model_.predict_on_batch([image[np.newaxis, :],
                                    sparse[np.newaxis, :]])[0]
  pred_lab = np.argmax(logits)
  soft_max = scipy.special.softmax(logits)
  print(f'Model predict: label: {pred_lab}, conf: {soft_max[pred_lab]}')


def run(cfg):
  """Get models."""
  ####
  # Data store, as sanity check on shapes
  builder = data2.get_builder(cfg)
  dataset = builder.as_dataset(rep=0, batch_size=BATCH_SIZE)['train']

  print('\nDataset shape')
  out_shapes = tf.compat.v1.data.get_output_shapes(dataset)
  print(out_shapes)
  ((im_s, sp_s), lab_s) = out_shapes
  print(im_s)
  print(im_s[1:])


  print('\nModel')

  ####
  # Model 2
  #print('\nModel')
  #model_ = model.model2_mnist.make_model()
  #model_.summary()

  ####
  # Model store, restored, blank model
  model_store = model.getmodelstore(cfg.model_savedir_lnk)
  blank_model = model_store.getblankmodel()
  #print('Model shape', blank_model.image_shape)
  describe_model(blank_model)
  model_store.load_weights(rep=0)
  describe_model(blank_model)
  _check_predict(blank_model)

  # assert dataset.output_shapes[0] == blank_model.image_shape

if __name__ == '__main__':
  run(cfg)
