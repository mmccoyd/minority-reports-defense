## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Load same pretrained layers into model."""

import tensorflow as tf

from tensorflow.keras import layers
from tensorflow.keras import Model
from client_model.imagenette import vgg

"""
- Load TF model converted from PyTorch.
- Load our VggFullBN arch
- Put Convented TF weights into our VggFull arch.
- Pull out lower layers in new model with
- Save those model weights
"""

FULL_MODEL = '../../results/vgg16-bn-full-pretrained'
CONV_WT = '../../results/vgg16-bn-conv_wt/save.tf'
CONV_MODEL = '../../results/vgg16-bn-conv_model'
NETTE_WT = '../../results/vgg16-bn-nette_wt/save.tf'

def use_pretrained(model, pretrained):
  """Set weights from stored ones."""
  vgg16 = tf.keras.models.load_model(pretrained)
  model.set_weights(vgg16.get_weights())

def main():

  # Get arch
  new_mod = vgg.VggFull()
  new_mod.summary()

  # Load pretrained
  use_pretrained(new_mod, FULL_MODEL)
  new_mod.summary()

  # Get Layers (Image, Sparse) -> MaxPool
  lay_image = new_mod.layers[0]
  lay_sparse = new_mod.layers[1]
  lay_maxpool = new_mod.layers[-7]

  # Get tensors
  ten_image = lay_image.input # 224x224x3
  ten_sparse = lay_sparse.input # 224x224x1
  ten_maxpool = lay_maxpool.output # 7x7x512


  ####
  # New Conv-only model

  model_conv = Model(inputs=[ten_image, ten_sparse], outputs=ten_maxpool)
  model_conv.compile(optimizer='adam', metrics=['accuracy'],
                 loss='categorical_crossentropy')
  print('\nConv Model')
  model_conv.summary()

  # Save weights
  model_conv.save_weights(CONV_WT)
  model_conv.save(CONV_MODEL)


  ####
  # New imagenette full model

  # Flatten
  f_ten = layers.Flatten()(ten_maxpool)

  # Dense
  f_ten = layers.Dense(100, use_bias=False)(f_ten)
  f_ten = layers.BatchNormalization()(f_ten)
  f_ten = layers.Activation('relu')(f_ten)
  f_ten = layers.Dropout(0.5)(f_ten)

  # Logit
  ten_nette = layers.Dense(10, use_bias=True, activation='softmax')(f_ten)

  model_nette = Model(inputs=[ten_image, ten_sparse], outputs=ten_nette)

  model_nette.compile(optimizer='adam', metrics=['accuracy'],
                 loss='categorical_crossentropy')
  print('\nImagenette Model')
  model_nette.summary()

  # Save weights
  model_nette.save_weights(NETTE_WT)

if __name__ == '__main__':
  main()
