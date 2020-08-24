## Copyright (C) 2018-2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Simple model takes (image, sparse), but ignores sparse. For debuging."""

import tensorflow as tf
from tensorflow.keras import layers

import client_model.mnist

class BatchNorm(client_model.mnist.MnistBase):
  """Keras MNIST CNN + BatchNormal   not 2x Dropout

  Ignores sparse input."""
  # pylint: disable=too-many-ancestors
  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    del s_ten

    con1 = 32
    con2 = 64
    den1 = 128
    print('CNN {}: con:{} BN con:{} BN dense:{} BN BN'.format(
      type(self).__name__, con1, con2, den1))

    ten = layers.Conv2D(con1, (3, 3), use_bias=False)(f_ten)
    ten = layers.BatchNormalization()(ten)
    ten = layers.Activation('relu', name='relu-1')(ten)

    ten = layers.Conv2D(con2, (3, 3), use_bias=False)(ten)
    ten = layers.BatchNormalization()(ten)
    ten = layers.Activation('relu', name='relu-2')(ten)

    ten = layers.MaxPooling2D(pool_size=(2, 2))(ten)
    ten = layers.Flatten()(ten)

    ten = layers.Dense(den1, use_bias=False)(ten)
    ten = layers.BatchNormalization(axis=1)(ten)
    ten = layers.Activation('relu', name='relu-3')(ten)

    ten = layers.Dense(client_model.mnist.NUM_LABELS, use_bias=False)(ten)
    ten = layers.BatchNormalization(axis=1, name='logit')(ten)

    return ten
