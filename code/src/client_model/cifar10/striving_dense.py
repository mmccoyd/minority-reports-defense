## Copyright (C) 2018-2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Model from 'Striving For Simplicity: The All Convolutional Net."""

import numpy as np
import tensorflow as tf
import tensorflow.keras as keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import LearningRateScheduler

import client_model.cifar10
import lib.util.tensor as tensor # for LayerImgToStr, _d_print

_d_print = tensor._d_print

STEPS_PER_EPOCH = 350
LR_BOUNDARIES = (np.array([200, 250, 300]) * STEPS_PER_EPOCH).tolist()
LR_VALUES = [1e-3, 1e-4, 1e-5, 1e-6]

DEBUG = True

class StrivingAllCnnC(client_model.cifar10.Cifar10Base):
  """All conv model.

  Code start point is copy of DeotteConvPoolSparse

  From paper:
  'Striving For Simplicity: The All Convolutional Net.' Spingerberg et al. 2015

  Paper details of training:
  - Epochs (3.2.1): 350
  - Learning rate (3.2.1):  [200, 250, 300]

  """
  # Optimizer:
  our_optimizer = keras.optimizers.SGD(
    learning_rate=keras.optimizers.schedules.PiecewiseConstantDecay(
      LR_BOUNDARIES, LR_VALUES),
    momentum=0.9)
  our_optimizer = keras.optimizers.Adam(
    learning_rate=keras.optimizers.schedules.ExponentialDecay(1e-3, 350, 0.95))


  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    del s_ten

    cn1 = 96, (3, 3)
    pl1 = 96, (3, 3)
    cn2 = 192, (3, 3)
    pl2 = 192, (3, 3)

    cn3 = 192, (3, 3)
    cn4 = 192, (1, 1)
    cn5 = 10, (1, 1)
    avg = (3, 3)

    drop_img = 0.2
    drop = 0.5

    print(f'CNN {type(self).__name__}: ')

    if False: #DEBUG: # print first 10 rows of first image in each batch
      f_ten = layers.Lambda(
        lambda p: tf.compat.v1.Print(
          p[0], [p[1]], 'CNN image rows ', first_n=300,
          summarize=10))([image, tensor.LayerImgToStr()(f_ten)])

    # Dropout on image
    #f_ten = layers.Dropout(drop_img, name='F-Drop_0')(f_ten)


    # Conv 1.1 and 1.2
    for sub in [1, 2]:
      f_ten = layers.Conv2D(cn1[0], cn1[1], padding='same',
                            name=f'Conv1.{sub}')(f_ten)
      _d_print(f_ten, f'Conv1.{sub} out')
      f_ten = layers.Activation('relu', name=f'Relu-1.{sub}')(f_ten)
      #f_ten = layers.BatchNormalization(name=f'Batnorm-1.{sub}')(f_ten)
      _d_print(f_ten, f'Conv1.{sub} out final')

    # Pool 1
    f_ten = layers.Conv2D(pl1[0], pl1[1], name='Pool1-Conv',
                          padding='same', strides=2)(f_ten)
    _d_print(f_ten, 'Poll 1 conv out')
    f_ten = layers.Activation('relu', name='Pool1-Relu')(f_ten)
    #f_ten = layers.BatchNormalization(name='Pool1-Batnorm')(f_ten)

    # Drop 1
    f_ten = layers.Dropout(drop, name='Drop1')(f_ten)


    # Conv 2.1 and 2.2
    for sub in [1, 2]:
      f_ten = layers.Conv2D(cn2[0], cn2[1], padding='same',
                            name=f'Conv2.{sub}')(f_ten)
      _d_print(f_ten, f'Conv2.{sub} out')
      f_ten = layers.Activation('relu', name=f'Relu-2.{sub}')(f_ten)
      #f_ten = layers.BatchNormalization(name=f'Batnorm-2.{sub}')(f_ten)
      _d_print(f_ten, f'Conv2.{sub} out final')

    # Pool 2
    f_ten = layers.Conv2D(pl2[0], pl2[1], name='Pool2-Conv',
                          padding='same', strides=2)(f_ten)
    _d_print(f_ten, 'Pool 2 conv out')
    f_ten = layers.Activation('relu', name='Pool2-Relu')(f_ten)
    #f_ten = layers.BatchNormalization(name='Pool2-Batnorm')(f_ten)

    # Drop 2
    f_ten = layers.Dropout(drop, name='Drop2')(f_ten)


    # Conv3
    f_ten = layers.Conv2D(cn3[0], cn3[1], name='Conv3')(f_ten)
    f_ten = layers.Activation('relu', name='Relu-3')(f_ten)
    _d_print(f_ten, 'Conv 3 out')

    # Conv4
    f_ten = layers.Conv2D(cn4[0], cn4[1], name='Conv4')(f_ten)
    f_ten = layers.Activation('relu', name='Relu-4')(f_ten)
    _d_print(f_ten, 'Conv 4 out')

    # Conv5
    f_ten = layers.Conv2D(cn5[0], cn5[1], name='Conv5')(f_ten)
    f_ten = layers.Activation('relu', name='Relu-5')(f_ten)
    _d_print(f_ten, 'Conv 5 out')

    # Average
    f_ten = layers.GlobalAveragePooling2D(name='Avg')(f_ten)
    _d_print(f_ten, 'Avg out')

    return f_ten  # logit
