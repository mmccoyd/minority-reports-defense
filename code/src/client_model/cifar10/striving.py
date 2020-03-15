## Copyright (C) 2018-2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Model from 'Striving For Simplicity: The All Convolutional Net."""

import tensorflow as tf
from tensorflow.keras import layers

import client_model.cifar10
from client_model.spaconv import SpaConv2D
import lib.util.tensor as tensor # for LayerImgToStr, _d_print

_d_print = tensor._d_print

class StrivingAllCnnCSparse(client_model.cifar10.Cifar10Base):
  """All conv model 

  Code start point is copy of DeotteConvPoolSparse

  From paper: 
  'Striving For Simplicity: The All Convolutional Net.' Spingerberg et al. 2015
  """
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

    if DEBUG: # print first 10 rows of first image in each batch
      f_ten = layers.Lambda(
        lambda p: tf.compat.v1.Print(
          p[0], [p[1]], 'CNN image rows ', first_n=300,
          summarize=10))([image, tensor.LayerImgToStr()(f_ten)])

    # Conv 1.1 and 1.2
    for sub in [1, 2]:
      lay = SpaConv2D(cn1[0], cn1[1], name=f'FS-Conv1.{sub}')
      f_ten, s_ten = lay([f_ten, s_ten])
      _d_print([f_ten, s_ten], f'MNIST out conv1.{sub}')
      f_ten = layers.Activation('relu', name=f'F-Relu-1.{sub}')(f_ten)
      f_ten = layers.BatchNormalization(name=f'F-Batnorm-1.{sub}')(f_ten)

    # Pool 1
    lay = SpaConv2D(pl1[0], pl1[1], name='F-Pool1-Conv',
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
      lay = SpaConv2D(cn2[0], cn2[1], name=f'FS-Conv2.{sub}')
      f_ten, s_ten = lay([f_ten, s_ten])
      _d_print([f_ten, s_ten], f'MNIST out conv2.{sub}')
      f_ten = layers.Activation('relu', name=f'F-Relu-2.{sub}')(f_ten)
      f_ten = layers.BatchNormalization(name=f'F-Batnorm-2.{sub}')(f_ten)

    # Pool 2
    lay = SpaConv2D(pl2[0], pl2[1], name='F-Pool2-Conv',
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
  
