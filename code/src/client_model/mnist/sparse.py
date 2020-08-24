## Copyright (C) 2018-2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Two sparse models LeNet and Ciresan."""

import tensorflow as tf
from tensorflow.keras import layers

import client_model.mnist
from client_model import SpaConv2D
import lib.util.tensor as tensor # for LayerImgToStr, _d_print

_d_print = tensor._d_print

DEBUG = False

class LeNet(client_model.mnist.MnistBase):
  """Tensorflow tutorial MNIST CNN aka LeNet-5.

  LeNet5 was:
    conv 5x5 -> max pool 2x2 -> 6 maps of 14x14
    conv 5b5 -> max pool 2x2 -> 16 maps of 5x5
  """
  # pylint: disable=too-many-ancestors
  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    # initially used keras.optimizers.Adam(lr=1e-4) with this
    con1 = 32
    con2 = 64
    den1 = 128
    drop = 0.5
    print('CNN {}: con:{} con:{} dense:{} drop:{:4.2f}'.format(
      type(self).__name__, con1, con2, den1, drop))

    #if DEBUG: # print first 10 rows of first image in each batch
    #  f_ten = layers.Lambda(
    #    lambda p: tf.compat.v1.Print(
    #      p[0], [p[1]], 'CNN image rows ', first_n=300,
    #      summarize=10))([image, tensor.LayerImgToStr()(f_ten)])

    # Conv 1 + pooling
    f_ten, s_ten = SpaConv2D(con1, (5, 5), use_bias=False,
                             name='FS-Conv1')([f_ten, s_ten])
    _d_print([f_ten, s_ten], 'MNIST first conv output')
    f_ten = layers.BatchNormalization()(f_ten)
    f_ten = layers.Activation('relu')(f_ten)

    f_ten = layers.MaxPooling2D(pool_size=(2, 2))(f_ten)
    s_ten = layers.MaxPooling2D(pool_size=(2, 2))(s_ten)
    _d_print([f_ten, s_ten], 'MNIST maxpool output')

    # Conv 2 + pooling
    f_ten, s_ten = SpaConv2D(con2, (5, 5), use_bias=False,
                             name='FS-Conv2')([f_ten, s_ten])
    _d_print([f_ten, s_ten], 'MNIST second conv output')
    f_ten = layers.BatchNormalization()(f_ten)
    f_ten = layers.Activation('relu')(f_ten)

    f_ten = layers.MaxPooling2D(pool_size=(2, 2))(f_ten)
    s_ten = layers.MaxPooling2D(pool_size=(2, 2))(s_ten) # not use

    # Flatten
    f_ten = layers.Flatten()(f_ten)

    f_ten = layers.Dense(den1, use_bias=True)(f_ten)
    f_ten = layers.Activation('relu')(f_ten)

    f_ten = layers.Dropout(drop)(f_ten)
    f_ten = layers.Dense(client_model.mnist.NUM_LABELS, use_bias=True,
                         name='logit')(f_ten)

    return f_ten


class Ciresan(client_model.mnist.MnistBase):
  """Ciresan': # 2012 Multi-column deep neural networks for im."""
  # pylint: disable=too-many-ancestors
  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    # initially used keras.optimizers.Adam(lr=1e-4) with this
    cn1 = 20, (4, 4)
    pl1 = (2, 2)
    cn2 = 40, (5, 5)
    pl2 = (3, 3)
    den1 = 150
    drop = 0.3
    print('CNN {}: con:{} pl: {} con:{} pl:{} dense:{} drop:{:4.2f}'.format(
      type(self).__name__, cn1, pl1, cn2, pl2, den1, drop))

    #if DEBUG: # print first 10 rows of first image in each batch
    #  f_ten = layers.Lambda(
    #    lambda p: tf.compat.v1.Print(
    #      p[0], [p[1]], 'CNN image rows ', first_n=300,
    #      summarize=10))([image, tensor.LayerImgToStr()(f_ten)])

    # Conv 1 + pooling
    f_ten, s_ten = SpaConv2D(cn1[0], cn1[1], use_bias=False,
                             name='FS-Conv1')([f_ten, s_ten])
    _d_print([f_ten, s_ten], 'MNIST first conv output')
    f_ten = layers.BatchNormalization()(f_ten)
    f_ten = layers.Activation('relu')(f_ten)

    f_ten = layers.MaxPooling2D(pool_size=pl1)(f_ten)
    s_ten = layers.MaxPooling2D(pool_size=pl1)(s_ten)
    _d_print([f_ten, s_ten], 'MNIST maxpool output')


    # Conv 2 + pooling
    f_ten, s_ten = SpaConv2D(cn2[0], cn2[1], use_bias=False,
                             name='FS-Conv2')([f_ten, s_ten])
    _d_print([f_ten, s_ten], 'MNIST second conv output')
    f_ten = layers.BatchNormalization()(f_ten)
    f_ten = layers.Activation('relu')(f_ten)

    f_ten = layers.MaxPooling2D(pool_size=pl2)(f_ten)
    s_ten = layers.MaxPooling2D(pool_size=pl2)(s_ten)

    # Flatten
    f_ten = layers.Flatten()(f_ten)

    f_ten = layers.Dense(den1, use_bias=True)(f_ten)
    f_ten = layers.Activation('relu')(f_ten)

    f_ten = layers.Dropout(drop)(f_ten)

    f_ten = layers.Dense(client_model.mnist.NUM_LABELS, use_bias=True,
                         name='logit')(f_ten)

    return f_ten
