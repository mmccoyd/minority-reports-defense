## Copyright (C) 2018-2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Deotte models: simple, advanced, sparse advanced."""

import tensorflow as tf
from tensorflow.keras import layers

import client_model.mnist
from client_model import SpaConv2D
import lib.util.tensor as tensor # for LayerImgToStr, _d_print

_d_print = tensor._d_print

DEBUG = False

class DeotteSimple(client_model.mnist.MnistBase):
  """Deotte simple. Fast training as ~47K weights.

  With: Double convolutions, BN
  Not with: Conv pooling

  https://www.kaggle.com/cdeotte/how-to-choose-cnn-architecture-mnist
  """
  # pylint: disable=too-many-ancestors
  # Warns (unused) sparsity input not tf.Input. Deotte..Sparse does not warn.

  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    del s_ten
    cn1 = 32, (3, 3)
    pl1 = (2, 2)
    cn2 = 64, (3, 3)
    pl2 = (2, 2)
    den1 = 128
    drop = 0.4
    print('CNN {}: con:{} pl: {} con:{} pl:{} dense:{} drop:{:4.2f}'.format(
      type(self).__name__, cn1, pl1, cn2, pl2, den1, drop))

    #if DEBUG: # print first 10 rows of first image in each batch
    #  f_ten = layers.Lambda(
    #    lambda p: tf.compat.v1.Print(
    #      p[0], [p[1]], 'CNN image rows ', first_n=300,
    #      summarize=10))([image, tensor.LayerImgToStr()(f_ten)])

    # Conv 1 + pooling
    f_ten = layers.Conv2D(cn1[0], cn1[1], use_bias=False)(f_ten)
    f_ten = layers.BatchNormalization()(f_ten)
    f_ten = layers.Activation('relu', name='relu-1-0')(f_ten)

    f_ten = layers.Conv2D(cn1[0], cn1[1], use_bias=False, padding='same')(f_ten)
    f_ten = layers.BatchNormalization()(f_ten)
    f_ten = layers.Activation('relu', name='relu-1-1')(f_ten)

    f_ten = layers.MaxPooling2D(pool_size=pl1)(f_ten)

    # Conv 2 + pooling
    f_ten = layers.Conv2D(cn2[0], cn2[1], use_bias=False)(f_ten)
    f_ten = layers.BatchNormalization()(f_ten)
    f_ten = layers.Activation('relu', name='relu-2-0')(f_ten)

    f_ten = layers.Conv2D(cn2[0], cn2[1], use_bias=False, padding='same')(f_ten)
    f_ten = layers.BatchNormalization()(f_ten)
    f_ten = layers.Activation('relu', name='relu-2-1')(f_ten)

    f_ten = layers.MaxPooling2D(pool_size=pl1)(f_ten)

    # Flatten
    f_ten = layers.Flatten()(f_ten)

    f_ten = layers.Dense(den1, use_bias=True)(f_ten)
    f_ten = layers.Activation('relu')(f_ten)

    f_ten = layers.Dropout(drop)(f_ten)

    f_ten = layers.Dense(client_model.mnist.NUM_LABELS, use_bias=True,
                         name='logit')(f_ten)

    return f_ten


class DeotteConvPool(client_model.mnist.MnistBase):
  """Deotte with double conv, conv pool, BN, Dropout as per Deotte chosen arch.

  Their chosen arch uses
  Conv1            Pool1           Conv2           Pool2          Dense1     D2
  32C5             P2              64C5            P2             128        10
  [32C3-BN-32C3-BN 32C5S2-BN D.4] [64C3-BN-64C3-BN 64C5S2-BN D.4] 128 BN D.4 10

  With relu for conv and pooling conv layers and dense except the last.
  This class replicates that.

  They:
  - augment with: rotate 10, zoom 10, height/width shift .1
  - train 60k images, for 45 epochs, batch 64
  - optimizer="adam", loss="categorical_crossentropy"
  - callback annealer = LearningRateScheduler(lambda x: 1e-3 * 0.95 ** x)
  - get average accuracy 99.641% with standard deviation 0.047%.

  Refs:
  * Picking arch: www.kaggle.com/cdeotte/how-to-choose-cnn-architecture-mnist
  * Running for accuracy: www.kaggle.com/cdeotte/25-million-images-0-99757-mnist
    - 45 epochs 90/10 split  eval on test
  * https://github.com/cdeotte/MNIST-CNN-99.75/blob/master/CNN.ipynb
    - 30 epochs 90/10 split  eval on test

  * On MNIST as Deotte, 30 epochs 90/10,   99.560 acc, 0.089 sd, n=5

  * without LR scheduler: and with out aug
  * On Fashion, used as above w/ 50 epochs gives: error 7.47 std:  0.23
  """
  # pylint: disable=too-many-ancestors
  # Warns (unused) sparsity input not tf.Input. Deotte..Sparse does not warn.

  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    del s_ten

    cn1 = 32, (3, 3)
    pl1 = 32, (5, 5)
    cn2 = 64, (3, 3)
    pl2 = 64, (5, 5)
    den1 = 128
    drop = 0.4
    print('CNN {}: con:{} pl: {} con:{} pl:{} dense:{} drop:{:4.2f}'.format(
      type(self).__name__, cn1, pl1, cn2, pl2, den1, drop))

    #if DEBUG: # print first 10 rows of first image in each batch
    #  f_ten = layers.Lambda(
    #    lambda p: tf.compat.v1.Print(
    #      p[0], [p[1]], 'CNN image rows ', first_n=300,
    #      summarize=10))([image, tensor.LayerImgToStr()(f_ten)])

    # Conv 1.1 and 1.2
    for _sub in [1, 2]:
      f_ten = layers.Conv2D(cn1[0], cn1[1], use_bias=True,
                            activation='relu')(f_ten)
      f_ten = layers.BatchNormalization()(f_ten)

    # Pool 1
    f_ten = layers.Conv2D(pl1[0], pl1[1], use_bias=True,
                          activation='relu', strides=2,
                          padding='same')(f_ten)
    f_ten = layers.BatchNormalization()(f_ten)

    f_ten = layers.Dropout(drop)(f_ten)

    # Conv 2.1 and 2.2
    for _sub in [1, 2]:
      f_ten = layers.Conv2D(cn2[0], cn2[1], use_bias=True,
                            activation='relu')(f_ten)
      f_ten = layers.BatchNormalization()(f_ten)

    # Pool 2
    f_ten = layers.Conv2D(pl2[0], pl2[1], use_bias=True,
                          activation='relu', strides=2,
                          padding='same')(f_ten)
    f_ten = layers.BatchNormalization()(f_ten)

    f_ten = layers.Dropout(drop)(f_ten)

    # Flatten
    f_ten = layers.Flatten()(f_ten)

    # Dense 1
    f_ten = layers.Dense(den1, use_bias=True, activation='relu')(f_ten)
    f_ten = layers.BatchNormalization()(f_ten)
    f_ten = layers.Dropout(drop)(f_ten)

    # Dense 2
    logit_tensor = layers.Dense(client_model.mnist.NUM_LABELS, use_bias=True,
                                name='logit')(f_ten)

    return logit_tensor


class DeotteConvPoolSparse(client_model.mnist.MnistBase):
  """Deotte with conv pool and sparsity for each convolution

  https://www.kaggle.com/cdeotte/how-to-choose-cnn-architecture-mnist"""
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

    #if DEBUG: # print first 10 rows of first image in each batch
    #  f_ten = layers.Lambda(
    #    lambda p: tf.compat.v1.Print(
    #      p[0], [p[1]], 'CNN image rows ', first_n=300,
    #      summarize=10))([image, tensor.LayerImgToStr()(f_ten)])

    # Conv 1.1 and 1.2
    for sub in [1, 2]:
      lay = SpaConv2D(cn1[0], cn1[1], use_bias=False, name=f'FS-Conv1.{sub}')
      f_ten, s_ten = lay([f_ten, s_ten])
      _d_print([f_ten, s_ten], f'MNIST out conv1.{sub}')
      f_ten = layers.Activation('relu', name=f'F-Relu-1.{sub}')(f_ten)
      f_ten = layers.BatchNormalization(name=f'F-Batnorm-1.{sub}')(f_ten)

    # Pool 1
    lay = SpaConv2D(pl1[0], pl1[1], use_bias=False, name='F-Pool1-Conv',
                    padding='same', strides=2)
    f_ten, _s_ten = lay([f_ten, s_ten])
    _d_print([f_ten, _s_ten], 'MNIST first poll conv out')
    f_ten = layers.Activation('relu', name='F-Pool1-Relu')(f_ten)
    f_ten = layers.BatchNormalization(name='F-Pool1-Batnorm')(f_ten)

    s_ten = layers.MaxPooling2D(pool_size=(2, 2), name='S-Pool1')(s_ten)
    _d_print(s_ten, 'MNIST first pool conv out REAL')

    f_ten = layers.Dropout(drop, name='F-Drop1')(f_ten)

    # Conv 2.1 and 2.2
    for sub in [1, 2]:
      lay = SpaConv2D(cn2[0], cn2[1], use_bias=False, name=f'FS-Conv2.{sub}')
      f_ten, s_ten = lay([f_ten, s_ten])
      _d_print([f_ten, s_ten], f'MNIST out conv2.{sub}')
      f_ten = layers.Activation('relu', name=f'F-Relu-2.{sub}')(f_ten)
      f_ten = layers.BatchNormalization(name=f'F-Batnorm-2.{sub}')(f_ten)

    # Pool 2
    lay = SpaConv2D(pl2[0], pl2[1], use_bias=False, name='F-Pool2-Conv',
                    padding='same', strides=2)
    f_ten, _s_ten = lay([f_ten, s_ten])
    _d_print([f_ten, _s_ten], 'MNIST second poll conv out')
    f_ten = layers.Activation('relu', name='F-Pool2-Relu')(f_ten)
    f_ten = layers.BatchNormalization(name='F-Pool2-Batnorm')(f_ten)

    #s_ten = layers.MaxPooling2D(pool_size=(2, 2))(s_ten)

    f_ten = layers.Dropout(drop, name='F-Drop2')(f_ten)

    # Flatten
    f_ten = layers.Flatten()(f_ten)
    # Dense 1
    f_ten = layers.Dense(den1, use_bias=True, activation='relu')(f_ten)
    f_ten = layers.BatchNormalization()(f_ten)
    f_ten = layers.Dropout(drop)(f_ten)
    # Dense 2
    logit_tensor = layers.Dense(client_model.mnist.NUM_LABELS, use_bias=True,
                                name='logit')(f_ten)

    return logit_tensor
