## Copyright (C) 2018-2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Model from 'Striving For Simplicity: The All Convolutional Net. Sparse."""

import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.callbacks import LearningRateScheduler

import client_model.cifar10
from client_model.spaconv import SpaConv2D
import lib.util.tensor as tensor # for LayerImgToStr, _d_print

_d_print = tensor._d_print

DEBUG = True

class StrivingAllCnnCSparse(client_model.cifar10.Cifar10Base):
  """All conv model, sparse.

  From paper:
  'Striving For Simplicity: The All Convolutional Net.' Spingerberg et al. 2015

  Paper details of training:
  - Epochs (3.2.1): 350
  - Learning rate (3.2.1):  [200, 250, 300]

  """
  learn_rate_sched = LearningRateScheduler(
    lambda ep: 0.001 if ep < 200 else (0.0001 if ep < 250 else
                                     (0.00001 if ep < 300 else 0.000001)),
    verbose=0)

  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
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
      f_ten, s_ten = SpaConv2D(cn1[0], cn1[1], padding='same',
                               name=f'FS-Conv1.{sub}')([f_ten, s_ten])
      _d_print([f_ten, s_ten], f'Conv1.{sub} out')
      f_ten = layers.Activation('relu', name=f'F-Relu-1.{sub}')(f_ten)
      f_ten = layers.BatchNormalization(name=f'F-Batnorm-1.{sub}')(f_ten)
      _d_print([f_ten, s_ten], f'Conv1.{sub} out final')

    # Pool 1
    f_ten, _s_ten = SpaConv2D(pl1[0], pl1[1], name='F-Pool1-Conv',
                              padding='same', strides=2)([f_ten, s_ten])
    _d_print([f_ten, _s_ten], 'Poll 1 conv out')
    f_ten = layers.Activation('relu', name='F-Pool1-Relu')(f_ten)
    f_ten = layers.BatchNormalization(name='F-Pool1-Batnorm')(f_ten)

    s_ten = layers.MaxPooling2D(pool_size=(2, 2), name='S-Pool1')(s_ten)
    _d_print(s_ten, 'Pool 1 conv out REAL')

    f_ten = layers.Dropout(drop, name='F-Drop1')(f_ten)


    # Conv 2.1 and 2.2
    for sub in [1, 2]:
      f_ten, s_ten = SpaConv2D(cn2[0], cn2[1], padding='same',
                               name=f'FS-Conv2.{sub}')([f_ten, s_ten])
      _d_print([f_ten, s_ten], f'Conv2.{sub} out')
      f_ten = layers.Activation('relu', name=f'F-Relu-2.{sub}')(f_ten)
      f_ten = layers.BatchNormalization(name=f'F-Batnorm-2.{sub}')(f_ten)
      _d_print([f_ten, s_ten], f'Conv2.{sub} out final')

    # Pool 2
    f_ten, s_ten = SpaConv2D(pl2[0], pl2[1], name='F-Pool2-Conv',
                             padding='same', strides=2)([f_ten, s_ten])
    _d_print([f_ten, s_ten], 'Pool 2 conv out')
    f_ten = layers.Activation('relu', name='F-Pool2-Relu')(f_ten)
    f_ten = layers.BatchNormalization(name='F-Pool2-Batnorm')(f_ten)

    s_ten = layers.MaxPooling2D(pool_size=(2, 2), name='S-Pool2')(s_ten)
    _d_print([f_ten, s_ten], 'Pool 2 conv out final')

    f_ten = layers.Dropout(drop, name='F-Drop2')(f_ten)



    # Conv3
    f_ten = layers.Conv2D(cn3[0], cn3[1], name='F-Conv3')(f_ten)
    f_ten = layers.Activation('relu', name='F-Relu-3')(f_ten)
    _d_print(f_ten, 'Conv 3 out')

    # Conv4
    f_ten = layers.Conv2D(cn4[0], cn4[1], name='F-Conv4')(f_ten)
    f_ten = layers.Activation('relu', name='F-Relu-4')(f_ten)
    _d_print(f_ten, 'Conv 4 out')

    # Conv5
    f_ten = layers.Conv2D(cn5[0], cn5[1], name='F-Conv5')(f_ten)
    f_ten = layers.Activation('relu', name='F-Relu-5')(f_ten)
    _d_print(f_ten, 'Conv 5 out')

    # Average
    f_ten = layers.GlobalAveragePooling2D(name='Avg')(f_ten)
    _d_print(f_ten, 'Avg out')

    return f_ten  # logit
