## Copyright (C) 2019 Ryan Roggenkemper <rroggenkemper@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

import tensorflow as tf
from tensorflow.keras import layers

import client_model.fashion_mnist
from client_model.spaconv import SpaConv2D
import lib.util.tensor as tensor # for LayerImgToStr, _d_print

_d_print = tensor._d_print

class VGGSparse(client_model.fashion_mnist.FashionBase):
  """Deotte + sparsity."""

  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""

    cn1 = 64, (3, 3)
    pl1 = 64, (5, 5)
    cn2 = 128, (3, 3)
    pl2 = 128, (5, 5)
    cn3 = 256, (3, 3)
    pl3 = 256, (5, 5)
    cn4 = 512, (3, 3)
    pl4 = 512, (5, 5)
    den1 = 4096
    drop = 0.5

    print('CNN {}: con:{} con:{} con:{}, con:{}, dense:{} drop:{:4.2f}'.format(
      type(self).__name__, cn1, cn2, cn3, cn4, den1, drop))

    # Conv 1.1 and 1.2
    for sub in [1, 2]:
      f_ten, s_ten = SpaConv2D(cn1[0], cn1[1], padding="same",
                               name='FS-Conv1.{}'.format(sub))([f_ten, s_ten])
      _d_print([f_ten, s_ten], 'FASHION out conv1.{}'.format(sub))
      f_ten = layers.Activation('relu', name='F-Relu-1.{}'.format(sub))(f_ten)

    # Pool 1
    f_ten = layers.MaxPooling2D(strides=(2,2), pool_size=(2, 2),
                                name='F-Pool1')(f_ten)
    _d_print(s_ten, 'FASHION first pool conv out REAL')
    s_ten = layers.MaxPooling2D(strides=(2,2), pool_size=(2, 2),
                                name='S-Pool1')(s_ten)

    # Conv 2.1, 2.2
    for sub in [1, 2]:
      f_ten, s_ten = SpaConv2D(cn1[0], cn1[1], padding="same",
                               name='FS-Conv2.{}'.format(sub))([f_ten, s_ten])
      _d_print([f_ten, s_ten], 'FASHION out conv2.{}'.format(sub))
      f_ten = layers.Activation('relu', name='F-Relu-2.{}'.format(sub))(f_ten)

    # Pool 2
    f_ten = layers.MaxPooling2D(strides=(2,2), pool_size=(2, 2),
                                name='F-Pool2')(f_ten)
    s_ten = layers.MaxPooling2D(strides=(2,2), pool_size=(2, 2),
                                name='S-Pool2')(s_ten)

    # Conv 3.1, 3.2, 3.3
    for sub in [1, 2, 3]:
      f_ten, s_ten = SpaConv2D(cn1[0], cn1[1], padding="same",
                               name='FS-Conv3.{}'.format(sub))([f_ten, s_ten])
      _d_print([f_ten, s_ten], 'FASHION out conv3.{}'.format(sub))
      f_ten = layers.Activation('relu', name='F-Relu-3.{}'.format(sub))(f_ten)

    # Pool 3
    f_ten = layers.MaxPooling2D(strides=(2,2), pool_size=(2, 2),
                                name='F-Pool3')(f_ten)
    s_ten = layers.MaxPooling2D(strides=(2,2), pool_size=(2, 2),
                                name='S-Pool3')(s_ten)

    # Conv 4.1, 4.2, 4.3
    for sub in [1, 2, 3]:
      f_ten, s_ten = SpaConv2D(cn1[0], cn1[1], padding="same",
                               name='FS-Conv4.{}'.format(sub))([f_ten, s_ten])
      _d_print([f_ten, s_ten], 'FASHION out conv4.{}'.format(sub))
      f_ten = layers.Activation('relu', name='F-Relu-4.{}'.format(sub))(f_ten)

    # Pool 4
    f_ten = layers.MaxPooling2D(strides=(2,2), pool_size=(2, 2),
                                name='F-Pool4')(f_ten)
    # pretty sure we don't need to pool s_ten again since there's
    # no more convolution after this
    # s_ten = layers.MaxPooling2D(strides=(2,2), pool_size=(2, 2),
    #                             name='S-Pool4')(s_ten)

    # Flatten
    f_ten = layers.Flatten()(f_ten)
    # Dense 1, 2
    f_ten = layers.Dense(den1, activation='relu', name="fc1")(f_ten)
    f_ten = layers.Dense(den1, activation='relu', name="fc2")(f_ten)
    f_ten = layers.Dropout(drop)(f_ten)
    # Dense 3 (final output, no softmax yet?)
    lay_logit = layers.Dense(client_model.fashion_mnist.NUM_LABELS,
                             use_bias=True, name='logit')(f_ten)

    return lay_logit
