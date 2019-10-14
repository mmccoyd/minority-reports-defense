## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Fashion MNIST CNNs.

Fashion provides base class features. Children just create Layer chain.

Subclasses:
* Deotte: standard advanced features
* DeotteSparse: sparsity invarient CNs
* GTSRBLike: quick clone of GTSRB solution

Deotte from www.kaggle.com/cdeotte/how-to-choose-cnn-architecture-mnist
"""

import os

import tensorflow as tf
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Lambda
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.models import Model

from lib.layer.spaconv import SpaConv2D
import lib.util.tensor # for LayerImgToStr, _d_print
from model.model_base import OurModel

_d_print = lib.util.tensor._d_print
_d_print = lambda a, b: 0

INPUT_SHAPE = (28, 28, 1) #data.set_mnist.SHAPE
NUM_LABELS = 10 # data.set_mnist.NUM_LABELS,

DEBUG = False

class FashionBase(OurModel):
  """Base for fashion CNNs. Defines input_shape. Children define layer logic."""
  # pylint: disable=too-few-public-methods
  input_shape = INPUT_SHAPE  # For parent constructor

class Deotte(FashionBase):
  """Two double-convs, conv-pooling, batch norm, drop out. No sparsity."""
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
      f_ten = Conv2D(cn1[0], cn1[1], use_bias=True, activation='relu')(f_ten)
      f_ten = BatchNormalization()(f_ten)

    # Pool 1
    f_ten = Conv2D(pl1[0], pl1[1], use_bias=True, activation='relu', strides=2,
                 padding='same')(f_ten)
    f_ten = BatchNormalization()(f_ten)
    f_ten = Dropout(drop)(f_ten)

    # Conv 2.1 and 2.2
    for sub in [1, 2]:
      f_ten = Conv2D(cn2[0], cn2[1], use_bias=True, activation='relu')(f_ten)
      f_ten = BatchNormalization()(f_ten)

    # Pool 2
    f_ten = Conv2D(pl2[0], pl2[1], use_bias=True, activation='relu', strides=2,
                 padding='same')(f_ten)
    f_ten = BatchNormalization()(f_ten)
    f_ten = Dropout(drop)(f_ten)

    # Flatten
    f_ten = Flatten()(f_ten)
    # Dense 1
    f_ten = Dense(den1, use_bias=True, activation='relu')(f_ten)
    f_ten = BatchNormalization()(f_ten)
    f_ten = Dropout(drop)(f_ten)
    # Dense 2
    lay_logit = Dense(NUM_LABELS, use_bias=True, name='logit')(f_ten)

    return lay_logit


class DeotteSparse(FashionBase):
  """Deotte + sparsity."""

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
      lay = SpaConv2D(cn1[0], cn1[1], name='FS-Conv1.{}'.format(sub))
      f_ten, s_ten = lay([f_ten, s_ten])
      _d_print([f_ten, s_ten], 'FASHION out conv1.{}'.format(sub))
      f_ten = Activation('relu', name='F-Relu-1.{}'.format(sub))(f_ten)
      f_ten = BatchNormalization(name='F-Batnorm-1.{}'.format(sub))(f_ten)

    # Pool 1
    lay = SpaConv2D(pl1[0], pl1[1], name='F-Pool1-Conv',
                    padding='same', strides=2)
    f_ten, _s_ten = lay([f_ten, s_ten])
    _d_print([f_ten, _s_ten], 'FASHION first poll conv out')
    f_ten = Activation('relu', name='F-Pool1-Relu')(f_ten)
    f_ten = BatchNormalization(name='F-Pool1-Batnorm')(f_ten)

    f_ten = Dropout(drop, name='F-Drop1')(f_ten)
    s_ten = MaxPooling2D(pool_size=(2, 2), name='S-Pool1')(s_ten)
    _d_print(s_ten, 'FASHION first pool conv out REAL')

    # Conv 2.1 and 2.2
    for sub in [1, 2]:
      lay = SpaConv2D(cn2[0], cn2[1], name='FS-Conv2.{}'.format(sub))
      f_ten, s_ten = lay([f_ten, s_ten])
      _d_print([f_ten, s_ten], 'FASHION out conv2.{}'.format(sub))
      f_ten = Activation('relu', name='F-Relu-2.{}'.format(sub))(f_ten)
      f_ten = BatchNormalization(name='F-Batnorm-2.{}'.format(sub))(f_ten)

    # Pool 2
    lay = SpaConv2D(pl2[0], pl2[1], name='F-Pool2-Conv',
                    padding='same', strides=2)
    f_ten, _s_ten = lay([f_ten, s_ten])
    _d_print([f_ten, _s_ten], 'FASHION second poll conv out')
    f_ten = Activation('relu', name='F-Pool2-Relu')(f_ten)
    f_ten = BatchNormalization(name='F-Pool2-Batnorm')(f_ten)

    f_ten = Dropout(drop, name='F-Drop2')(f_ten)
    #s_ten = MaxPooling2D(pool_size=(2, 2))(s_ten)

    # Flatten
    f_ten = Flatten()(f_ten)
    # Dense 1
    f_ten = Dense(den1, use_bias=True, activation='relu')(f_ten)
    f_ten = BatchNormalization()(f_ten)
    f_ten = Dropout(drop)(f_ten)
    # Dense 2
    lay_logit = Dense(NUM_LABELS, use_bias=True, name='logit')(f_ten)

    return lay_logit


class GTSRBLike(FashionBase):
  """."""
  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    con1 = 120 #100
    con2 = 180 #150
    con3 = 280 #250
    den1 = 250 #200

    print('CNN {}: con {} con {} con {} dense {}'.format(
      cnn_name, con1, con2, con3, den1))

    # Conv 1 + pooling
    si_lay_1 = SparseInvConv2D(con1, (3, 3),
                               use_bias=False)([image, sparsity])
    _d_print(si_lay_1, 'GTSRB conv1 output')
    f_lay = BatchNormalization()(si_lay_1[0])
    f_lay = Activation('relu')(f_lay)

    f_lay = MaxPooling2D(pool_size=(2, 2))(f_lay)
    s_lay = MaxPooling2D(pool_size=(2, 2))(si_lay_1[1])
    _d_print(f_lay, 'GTSRB maxpool1 feature output')
    _d_print(s_lay, 'GTSRB maxpool1 sparsity output')


    # Conv 2 + pooling
    si_lay_2 = SparseInvConv2D(con2, (4, 4), use_bias=False)([f_lay, s_lay])
    _d_print(si_lay_2, 'GTSRB conv2 output')
    f_lay = BatchNormalization()(si_lay_2[0])
    f_lay = Activation('relu')(f_lay)

    f_lay = MaxPooling2D(pool_size=(2, 2))(f_lay)
    s_lay = MaxPooling2D(pool_size=(2, 2))(si_lay_2[1])
    _d_print(f_lay, 'GTSRB maxpool2 feature output')
    _d_print(s_lay, 'GTSRB maxpool2 sparsity output')


    # Conv 3 + pooling
    si_lay_3 = SparseInvConv2D(con3, (3, 3), use_bias=False)([f_lay, s_lay])
    _d_print(si_lay_3, 'GTSRB conv3 output')
    f_lay = BatchNormalization()(si_lay_3[0])
    f_lay = Activation('relu')(f_lay)

    f_lay = MaxPooling2D(pool_size=(2, 2))(f_lay)
    s_lay = MaxPooling2D(pool_size=(2, 2))(si_lay_3[1]) # Not use
    _d_print(f_lay, 'GTSRB maxpool3 feature output')


    # Flatten
    f_lay = Flatten()(f_lay)
    # Dense 1
    lay = Dense(den1, use_bias=False)(f_lay)
    lay = BatchNormalization()(lay)
    lay = Activation('relu')(lay)
    # Dense 2
    lay = Dense(NUM_LABELS, use_bias=True)(lay)
    lay_logit = Activation('relu')(lay)

    return lay_logit
