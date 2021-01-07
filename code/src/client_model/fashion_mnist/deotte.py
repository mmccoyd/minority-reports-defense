## Copyright (C) 2018-2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Deotte CNN used for Fashion MNIST, though it was designed for MNIST."""

import tensorflow as tf
from tensorflow.keras import layers

import client_model.fashion_mnist
from client_model import SpaConv2D
import lib.util.tensor as tensor # for LayerImgToStr, _d_print

_d_print = tensor._d_print

class Deotte(client_model.fashion_mnist.FashionBase):
  """Two double-convs, conv-pooling, batch norm, drop out. No sparsity.

  From: www.kaggle.com/cdeotte/how-to-choose-cnn-architecture-mnist
  """
  # pylint: disable=too-many-ancestors
  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    del s_ten # Unused
    cn1 = 32, (3, 3)
    pl1 = 32, (5, 5)
    cn2 = 64, (3, 3)
    pl2 = 64, (5, 5)
    den1 = 128
    drop = 0.4

    print('CNN {}: con:{} pl: {} con:{} pl:{} dense:{} drop:{:4.2f}'.format(
      type(self).__name__, cn1, pl1, cn2, pl2, den1, drop))

    # Conv 1.1 and 1.2
    for _sub in [1, 2]:
      f_ten = layers.Conv2D(cn1[0], cn1[1], use_bias=True,
                            activation='relu')(f_ten)
      f_ten = layers.BatchNormalization()(f_ten)

    # Pool 1
    f_ten = layers.Conv2D(pl1[0], pl1[1], use_bias=True, activation='relu',
                          strides=2, padding='same')(f_ten)
    f_ten = layers.BatchNormalization()(f_ten)
    f_ten = layers.Dropout(drop)(f_ten)

    # Conv 2.1 and 2.2
    for _sub in [1, 2]:
      f_ten = layers.Conv2D(cn2[0], cn2[1], use_bias=True,
                            activation='relu')(f_ten)
      f_ten = layers.BatchNormalization()(f_ten)

    # Pool 2
    f_ten = layers.Conv2D(pl2[0], pl2[1], use_bias=True, activation='relu',
                          strides=2, padding='same')(f_ten)
    f_ten = layers.BatchNormalization()(f_ten)
    f_ten = layers.Dropout(drop)(f_ten)

    # Flatten
    f_ten = layers.Flatten()(f_ten)
    # Dense 1
    f_ten = layers.Dense(den1, use_bias=True, activation='relu')(f_ten)
    f_ten = layers.BatchNormalization()(f_ten)
    f_ten = layers.Dropout(drop)(f_ten)
    # Dense 2
    lay_logit = layers.Dense(client_model.fashion_mnist.NUM_LABELS,
                             use_bias=True, name='logit')(f_ten)

    return lay_logit

class DeotteSparse(client_model.fashion_mnist.FashionBase):
  """Deotte + sparsity."""
  # pylint: disable=too-many-ancestors

  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""

    cn1 = 32, (3, 3)
    pl1 = 32, (5, 5)
    cn2 = 64, (3, 3)
    pl2 = 64, (5, 5)
    den1 = 128
    drop = 0.4

    print('CNN {}: con:{} pl: {} con:{} pl:{} dense:{} drop:{:4.2f}'.format(
      type(self).__name__, cn1, pl1, cn2, pl2, den1, drop))

    # Conv 1.1 and 1.2
    for sub in [1, 2]:
      lay = SpaConv2D(cn1[0], cn1[1], use_bias=False,
                      name='FS-Conv1.{}'.format(sub))
      f_ten, s_ten = lay([f_ten, s_ten])
      _d_print([f_ten, s_ten], 'FASHION out conv1.{}'.format(sub))
      f_ten = layers.Activation('relu', name='F-Relu-1.{}'.format(sub))(f_ten)
      f_ten = layers.BatchNormalization(
        name='F-Batnorm-1.{}'.format(sub))(f_ten)

    # Pool 1
    lay = SpaConv2D(pl1[0], pl1[1], name='F-Pool1-Conv',
                    padding='same', strides=2, use_bias=False)
    f_ten, _s_ten = lay([f_ten, s_ten])
    _d_print([f_ten, _s_ten], 'FASHION first poll conv out')
    f_ten = layers.Activation('relu', name='F-Pool1-Relu')(f_ten)
    f_ten = layers.BatchNormalization(name='F-Pool1-Batnorm')(f_ten)

    f_ten = layers.Dropout(drop, name='F-Drop1')(f_ten)
    s_ten = layers.MaxPooling2D(pool_size=(2, 2), name='S-Pool1')(s_ten)
    _d_print(s_ten, 'FASHION first pool conv out REAL')

    # Conv 2.1 and 2.2
    for sub in [1, 2]:
      lay = SpaConv2D(cn2[0], cn2[1], use_bias=False,
                      name='FS-Conv2.{}'.format(sub))
      f_ten, s_ten = lay([f_ten, s_ten])
      _d_print([f_ten, s_ten], 'FASHION out conv2.{}'.format(sub))
      f_ten = layers.Activation('relu', name='F-Relu-2.{}'.format(sub))(f_ten)
      f_ten = layers.BatchNormalization(
        name='F-Batnorm-2.{}'.format(sub))(f_ten)

    # Pool 2
    lay = SpaConv2D(pl2[0], pl2[1], name='F-Pool2-Conv',
                    padding='same', strides=2, use_bias=False)
    f_ten, _s_ten = lay([f_ten, s_ten])
    _d_print([f_ten, _s_ten], 'FASHION second poll conv out')
    f_ten = layers.Activation('relu', name='F-Pool2-Relu')(f_ten)
    f_ten = layers.BatchNormalization(name='F-Pool2-Batnorm')(f_ten)

    f_ten = layers.Dropout(drop, name='F-Drop2')(f_ten)
    #s_ten = MaxPooling2D(pool_size=(2, 2))(s_ten)

    # Flatten
    f_ten = layers.Flatten()(f_ten)
    # Dense 1
    f_ten = layers.Dense(den1, use_bias=True, activation='relu')(f_ten)
    f_ten = layers.BatchNormalization()(f_ten)
    f_ten = layers.Dropout(drop)(f_ten)
    # Dense 2
    lay_logit = layers.Dense(client_model.fashion_mnist.NUM_LABELS,
                             use_bias=True, name='logit')(f_ten)

    return lay_logit
