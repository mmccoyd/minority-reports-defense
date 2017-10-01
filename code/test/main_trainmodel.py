## main_trainmodel.py - Test trainmodel by reproducing its log
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Reload models and print data permutation and accuracy of model.
Sanity check that train model did its job.
"""
import configparser
import os

import keras
from keras.layers import Input, Activation
from keras.models import Model
import tensorflow as tf

from config import DEFAULT_MODELS
from config import CNN_CONF_FILE, TRAIN_CONF_FILE, MODELS_REPS_DIR
from config import DATA_PERMUTE_FILE, MODEL_ALL_PIXELS

from AreaDropoutLayer import AreaDropOutLayer
import config
import cnn
from data.generator import GenFactory
import data.mnist

OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore

def confidence(_y_true, y_pred):
  """Return confidence of top output label."""
  return tf.reduce_mean(tf.reduce_max(y_pred, axis=1), name='confidence')

def main() -> None:
  # print(os.getcwd())
  # Get needed file objects
  cnn_file = open(os.path.join(DEFAULT_MODELS, CNN_CONF_FILE), 'r')
  train_file = open(os.path.join(DEFAULT_MODELS, TRAIN_CONF_FILE), 'r')

  # Create CNN, with initial zero weights, from saved config file
  cnn_logit = cnn.OurCNN.fromconfigfile(cnn_file)

  # Load config data used in training   # TODO abstract somewhere
  train_cfg = configparser.ConfigParser()
  with train_file as in_file:
    train_cfg.read_file(in_file)
  trim = train_cfg['Data'].getint('trim')
  ratio = train_cfg['Data'].getfloat('ratio')
  repeats = train_cfg['Train'].getint('repeats')
  epochs = train_cfg['Train'].getint('epochs')
  obscure = train_cfg['Train'].getint('obscure')

  # Get data and generator factory
  (x_train, y_train), (_x_test, _y_test) = data.mnist.load_data(trim)
  gen_fact = GenFactory(x_train, y_train)

  # Create dropout layer
  dropout_layer = AreaDropOutLayer()
  dropout_layer.setSize(0)
  dropout_layer.setCorner((0, 0))

  # Model: Softmax prediction
  # Image -> AreaDrop -> cnn_logit -> softmax
  place_img = Input(shape=cnn_logit.inputshape, name='img')
  lay_drop = dropout_layer(place_img)
  lay_logit = cnn_logit(lay_drop)
  model_soft = Model(inputs=place_img,
                     outputs=Activation('softmax')(lay_logit))
  model_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
                     optimizer=OPTIMIZER, metrics=['accuracy', confidence])

  for rep in range(repeats):
    # Load data permutation
    with open(
        os.path.join(DEFAULT_MODELS, MODELS_REPS_DIR.format(rep=rep),
                     DATA_PERMUTE_FILE),
        'r') as perm_file:
      gen_fact.load_ratio_perm(perm_file)
    # Print data permutation
    print('Data perm\n', gen_fact.records.id[:35])

    # Load model file
    cnn_logit.load_weights(
      os.path.join(DEFAULT_MODELS, MODELS_REPS_DIR.format(rep=rep),
                   MODEL_ALL_PIXELS))

    # Get validation predictions
    my_gen, batches = (gen_fact.valid(as_tuple=True),
                       gen_fact.valid_batches)
    res = model_soft.evaluate_generator(my_gen, batches)
    print('res', res)

if __name__ == '__main__':
  main()
