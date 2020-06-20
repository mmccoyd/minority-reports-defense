## Copyright (C) 2018-2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Simple model takes (image, sparse), but ignores sparse. For debuging."""

import tensorflow as tf
from tensorflow.keras import layers

import client_model.cifar10
from client_model.spaconv import SpaConv2D
import lib.util.tensor as tensor # for LayerImgToStr, _d_print

_d_print = tensor._d_print

class Simple(client_model.cifar10.Cifar10Base):
  """Simple Keras example model. 75-79% accuracy.

    '75% validation accuracy in 25 epochs, and 79% after 50 epochs.
     (it's still underfitting at that point, though)'
     - https://keras.io/examples/cifar10_cnn/
  """
  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    #
    cn1 = 32, (3, 3)
    cn2 = 32, (3, 3)
    drop1 = 0.25

    cn3 = 64, (3, 3)
    cn4 = 64, (3, 3)
    drop2 = 0.25

    dn1 = 512
    drop3 = 0.5

    print('CNN {}: con:{} BN con:{} BN dense:{} BN BN'.format(
      type(self).__name__, cn1, cn2, dn1))

    # Conv set 1
    ten = layers.Conv2D(cn1[0], cn1[1], padding='same', use_bias=False)(f_ten)
    ten = layers.BatchNormalization()(ten)
    ten = layers.Activation('relu', name='relu-1')(ten)

    ten = layers.Conv2D(cn2[0], cn2[1], use_bias=False)(ten)
    ten = layers.BatchNormalization()(ten)
    ten = layers.Activation('relu', name='relu-2')(ten)

    ten = layers.MaxPooling2D(pool_size=(2, 2))(ten)
    ten = layers.Dropout(drop1, name='F-Drop1')(ten)

    # Conv set 2 (same but 64)
    ten = layers.Conv2D(cn3[0], cn3[1], padding='same', use_bias=False)(f_ten)
    ten = layers.BatchNormalization()(ten)
    ten = layers.Activation('relu', name='relu-3')(ten)

    ten = layers.Conv2D(cn4[0], cn4[1], use_bias=False)(ten)
    ten = layers.BatchNormalization()(ten)
    ten = layers.Activation('relu', name='relu-4')(ten)

    ten = layers.MaxPooling2D(pool_size=(2, 2))(ten)
    ten = layers.Dropout(drop2, name='F-Drop2')(ten)

    # Dense
    ten = layers.Flatten()(ten)
    ten = layers.Dense(dn1, use_bias=False)(ten)
    ten = layers.BatchNormalization(axis=1)(ten)
    ten = layers.Activation('relu', name='relu-d')(ten)
    ten = layers.Dropout(drop3, name='F-Drop3')(ten)

    ten = layers.Dense(client_model.cifar10.NUM_LABELS, use_bias=False,
                       name='logit')(ten)

    return ten

class SimpleSparse(client_model.cifar10.Cifar10Base):
  """Simple Keras example model, but with sparcity invarient convolutions.

  50 epochs gives 81% accuracy.
  """
  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    #
    cn1 = 32, (3, 3)
    cn2 = 32, (3, 3)
    drop1 = 0.25

    cn3 = 64, (3, 3)
    cn4 = 64, (3, 3)
    drop2 = 0.25

    dn1 = 512
    drop3 = 0.5

    print('CNN {}: con:{} BN con:{} BN dense:{} BN BN'.format(
      type(self).__name__, cn1, cn2, dn1))

    # Conv set 1
    f_ten, s_ten = SpaConv2D(cn1[0], cn1[1], padding='same',
                             use_bias=False, name='cov1')(
      [f_ten, s_ten])
    _d_print([f_ten, s_ten], 'CIFAR10 first conv output')
    f_ten = layers.BatchNormalization()(f_ten)
    f_ten = layers.Activation('relu', name='relu-1')(f_ten)

    f_ten, s_ten = SpaConv2D(cn2[0], cn2[1],
                             use_bias=False, name='cov2')([f_ten, s_ten])
    f_ten = layers.BatchNormalization()(f_ten)
    f_ten = layers.Activation('relu', name='relu-2')(f_ten)

    f_ten = layers.MaxPooling2D(pool_size=(2, 2))(f_ten)
    f_ten = layers.Dropout(drop1, name='F-Drop1')(f_ten)

    s_ten = layers.MaxPooling2D(pool_size=(2, 2))(s_ten)

    # Conv set 2 (same but 64)
    f_ten, s_ten = SpaConv2D(cn3[0], cn3[1],
                             padding='same', use_bias=False, name='cov3')(
      [f_ten, s_ten])
    _d_print([f_ten, s_ten], 'CIFAR10 second conv output')
    f_ten = layers.BatchNormalization()(f_ten)
    f_ten = layers.Activation('relu', name='relu-3')(f_ten)

    f_ten, s_ten = SpaConv2D(cn4[0], cn4[1],
                             use_bias=False, name='cov4')([f_ten, s_ten])
    f_ten = layers.BatchNormalization()(f_ten)
    f_ten = layers.Activation('relu', name='relu-4')(f_ten)

    f_ten = layers.MaxPooling2D(pool_size=(2, 2))(f_ten)
    f_ten = layers.Dropout(drop2, name='F-Drop2')(f_ten)

    s_ten = layers.MaxPooling2D(pool_size=(2, 2))(s_ten)  # not use

    # Dense
    f_ten = layers.Flatten()(f_ten)
    f_ten = layers.Dense(dn1, use_bias=False)(f_ten)
    f_ten = layers.BatchNormalization(axis=1)(f_ten)
    f_ten = layers.Activation('relu', name='relu-d')(f_ten)
    f_ten = layers.Dropout(drop3, name='F-Drop3')(f_ten)

    f_ten = layers.Dense(client_model.cifar10.NUM_LABELS, use_bias=False,
                       name='logit')(f_ten)

    return f_ten
