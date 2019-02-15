## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Keras based (E)MNIST CNNs.

Subclasses:
* LeNet: LeNet-5 type tensorflow example one.
* BatchNorm: keras example but with dropout changed to BatchNormalization.
* Ciresan: multi column deep
* Deotte:
* DeotteConvPool
* DeotteConvPoolSparse1

"""

import os

from keras.layers import Input
from keras.layers import Dense, Dropout, Activation, Flatten
from keras.layers import Conv2D, MaxPooling2D
from keras.layers import Lambda
from keras.layers import BatchNormalization
from keras.models import Model

import tensorflow as tf

from mods_keras.convolutional import SparseInvConv2D

import model.model_base  # for OurModel
import util.tensor  # for LayerImgToStr, _d_print

_d_print = util.tensor._d_print

DEBUG = False

INPUT_SHAPE = (28, 28, 1) #data.set_mnist.SHAPE
NUM_LABELS = 10 # data.set_mnist.NUM_LABELS,

class MnistBase(model.model_base.OurModel):
  """Base class for MNIST prediction CNN.

  Handles save location issues. Children define layer logic."""
  # pylint: disable=too-few-public-methods

  @classmethod
  def fromconfigfile(cls, cfg_file_obj):
    """Build the CNN from config file."""
    with cfg_file_obj as conf_file:
      line = conf_file.readline().split(' ')
    (img_size, channels, num_labels, cnn_name) = line
    return cls(int(img_size), int(channels), int(num_labels), cnn_name)

  def __init__(self,
               save: bool = False, # save a config file
               store_base: str = None, # to save config file
               ):
    """Build model."""
    print('{}.{}'.format(type(self).__module__, type(self).__name__))

    # Save parameters to file
    if save:
      with open(os.path.join(store_base, model.model_base._CNN_CONF),
                'w') as conf_file:
        conf_file.write("{} {} {}".format(
          INPUT_SHAPE, NUM_LABELS, type(self).__name__))

    # Helper properties
    self.inputshape = INPUT_SHAPE

    # Inputs
    place_image = Input(shape=INPUT_SHAPE, name='image',)
    place_sparsity = Input(shape=INPUT_SHAPE, name='sparsity',)

    lay_logit = self._create(place_image, place_sparsity)

    inner_model = Model(inputs=[place_image, place_sparsity], outputs=lay_logit)
    print('\n\n inner_model')
    inner_model.summary()
    inner_layer = inner_model([place_image, place_sparsity])

    soft_max = Activation('softmax', name='softmax')(inner_layer)

    super().__init__(inputs=[place_image, place_sparsity], outputs=soft_max)

class LeNet(MnistBase):
  """Tensorflow tutorial MNIST CNN aka LeNet-5.

  LeNet5 was:
    conv 5x5 -> max pool 2x2 -> 6 maps of 14x14
    conv 5b5 -> max pool 2x2 -> 16 maps of 5x5
  """
  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    # initially used keras.optimizers.Adam(lr=1e-4) with this
    con1 = 32
    con2 = 64
    den1 = 128
    drop = 0.5
    print('CNN {}: con:{} con:{} dense:{} drop:{:4.2f}'.format(
      type(self).__name__, con1, con2, den1, drop))

    if DEBUG: # print first 10 rows of first image in each batch
      f_ten = Lambda(
        lambda p: tf.Print(
          p[0], [p[1]], 'CNN image rows ', first_n=300,
          summarize=10))([image, util.tensor.LayerImgToStr()(f_ten)])

    # Conv 1 + pooling
    si_lay_1 = SparseInvConv2D(con1, (5, 5), use_bias=True)([f_ten, s_ten])
    _d_print(si_lay_1, 'MNIST first conv output')
    f_lay = BatchNormalization()(si_lay_1[0])
    f_lay = Activation('relu')(f_lay)

    f_lay = MaxPooling2D(pool_size=(2, 2))(f_lay)
    s_lay = MaxPooling2D(pool_size=(2, 2))(si_lay_1[1])
    _d_print(f_lay, 'MNIST feature maxpool output')
    _d_print(s_lay, 'MNIST sparsity maxpool output')

    # Conv 2 + pooling
    si_lay_2 = SparseInvConv2D(con2, (5, 5), use_bias=True)([f_lay, s_lay])
    _d_print(si_lay_2, 'MNIST second conv output')
    f_lay = BatchNormalization()(si_lay_2[0])
    f_lay = Activation('relu')(f_lay)

    f_lay = MaxPooling2D(pool_size=(2, 2))(f_lay)
    s_lay = MaxPooling2D(pool_size=(2, 2))(si_lay_2[1]) # not use

    # Flatten
    lay = Flatten()(f_lay)

    lay = Dense(den1, use_bias=True)(lay)
    lay = Activation('relu')(lay)

    lay = Dropout(drop)(lay)
    lay = Dense(NUM_LABELS, use_bias=True, name='logit')(lay)

    return lay

class BatchNorm(MnistBase):
  """Keras MNIST CNN + BatchNormal   not 2x Dropout"""
  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    # For EMNIST
    # initially used keras.optimizers.Adadelta() with this
    con1 = 32
    con2 = 64
    den1 = 128
    print('CNN {}: con:{} BN con:{} BN dense:{} BN BN'.format(
      type(self).__name__, con1, con2, den1))

    lay = Conv2D(con1, (3, 3), use_bias=False)(f_ten)
    lay = BatchNormalization()(lay)
    lay = Activation('relu', name='relu-1')(lay)

    lay = Conv2D(con2, (3, 3), use_bias=False)(lay)
    lay = BatchNormalization()(lay)
    lay = Activation('relu', name='relu-2')(lay)

    lay = MaxPooling2D(pool_size=(2, 2))(lay)
    lay = Flatten()(lay)

    lay = Dense(den1, use_bias=False)(lay)
    lay = BatchNormalization(axis=1)(lay)
    lay = Activation('relu', name='relu-3')(lay)

    lay = Dense(NUM_LABELS, use_bias=False)(lay)
    lay = BatchNormalization(axis=1, name='logit')(lay)

    return lay


class Ciresan(MnistBase):
  """Ciresan': # 2012 Multi-column deep neural networks for im."""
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

    if DEBUG: # print first 10 rows of first image in each batch
      f_ten = Lambda(
        lambda p: tf.Print(
          p[0], [p[1]], 'CNN image rows ', first_n=300,
          summarize=10))([image, util.tensor.LayerImgToStr()(f_ten)])

    # Conv 1 + pooling
    si_lay_1 = SparseInvConv2D(cn1[0], cn1[1], use_bias=True)(
      [f_ten, s_ten])
    _d_print(si_lay_1, 'MNIST first conv output')
    f_lay = BatchNormalization()(si_lay_1[0])
    f_lay = Activation('relu')(f_lay)

    f_lay = MaxPooling2D(pool_size=pl1)(f_lay)
    s_lay = MaxPooling2D(pool_size=pl1)(si_lay_1[1])
    _d_print(f_lay, 'MNIST feature maxpool output')
    _d_print(s_lay, 'MNIST sparsity maxpool output')


    # Conv 2 + pooling
    si_lay_2 = SparseInvConv2D(cn2[0], cn2[1], use_bias=True)([f_lay, s_lay])
    _d_print(si_lay_2, 'MNIST second conv output')
    f_lay = BatchNormalization()(si_lay_2[0])
    f_lay = Activation('relu')(f_lay)

    f_lay = MaxPooling2D(pool_size=pl2)(f_lay)
    s_lay = MaxPooling2D(pool_size=pl2)(si_lay_2[1])

    # Flatten
    lay = Flatten()(f_lay)

    lay = Dense(den1, use_bias=True)(lay)
    lay = Activation('relu')(lay)

    lay = Dropout(drop)(lay)

    lay = Dense(NUM_LABELS, use_bias=True, name='logit')(lay)

    return lay


class Deotte(MnistBase):
  """Deotte simple

  https://www.kaggle.com/cdeotte/how-to-choose-cnn-architecture-mnist"""
  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    cn1 = 32, (3, 3)
    pl1 = (2, 2)
    cn2 = 64, (3, 3)
    pl2 = (2, 2)
    den1 = 128
    drop = 0.4
    print('CNN {}: con:{} pl: {} con:{} pl:{} dense:{} drop:{:4.2f}'.format(
      type(self).__name__, cn1, pl1, cn2, pl2, den1, drop))

    if DEBUG: # print first 10 rows of first image in each batch
      f_ten = Lambda(
        lambda p: tf.Print(
          p[0], [p[1]], 'CNN image rows ', first_n=300,
          summarize=10))([image, util.tensor.LayerImgToStr()(f_ten)])

    # Conv 1 + pooling
    lay = Conv2D(cn1[0], cn1[1], use_bias=False)(f_ten)
    lay = BatchNormalization()(lay)
    lay = Activation('relu', name='relu-1-0')(lay)

    lay = Conv2D(cn1[0], cn1[1], use_bias=False, padding='same')(lay)
    lay = BatchNormalization()(lay)
    lay = Activation('relu', name='relu-1-1')(lay)

    lay = MaxPooling2D(pool_size=pl1)(lay)

    # Conv 2 + pooling
    lay = Conv2D(cn2[0], cn2[1], use_bias=False)(lay)
    lay = BatchNormalization()(lay)
    lay = Activation('relu', name='relu-2-0')(lay)

    lay = Conv2D(cn2[0], cn2[1], use_bias=False, padding='same')(lay)
    lay = BatchNormalization()(lay)
    lay = Activation('relu', name='relu-2-1')(lay)

    lay = MaxPooling2D(pool_size=pl1)(lay)

    # Flatten
    lay = Flatten()(lay)

    lay = Dense(den1, use_bias=True)(lay)
    lay = Activation('relu')(lay)

    lay = Dropout(drop)(lay)

    lay = Dense(NUM_LABELS, use_bias=True, name='logit')(lay)

    return lay

class DeotteConvPool(MnistBase):
  """Deotte  with conv pool

  https://www.kaggle.com/cdeotte/how-to-choose-cnn-architecture-mnist"""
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
      f_ten = Lambda(
        lambda p: tf.Print(
          p[0], [p[1]], 'CNN image rows ', first_n=300,
          summarize=10))([image, util.tensor.LayerImgToStr()(f_ten)])

    # Conv 1 + pooling
    lay = Conv2D(cn1[0], cn1[1], use_bias=True, activation='relu')(f_ten)
    lay = BatchNormalization()(lay)

    lay = Conv2D(cn1[0], cn1[1], use_bias=True, activation='relu')(lay)
    lay = BatchNormalization()(lay)

    lay = Conv2D(pl1[0], pl1[1], use_bias=True, activation='relu',
                 padding='same',
                 strides=2)(lay)
    lay = BatchNormalization()(lay)
    lay = Dropout(drop)(lay)


    # Conv 2 + pooling
    lay = Conv2D(cn2[0], cn2[1], use_bias=True, activation='relu')(lay)
    lay = BatchNormalization()(lay)

    lay = Conv2D(cn2[0], cn2[1], use_bias=True, activation='relu')(lay)
    lay = BatchNormalization()(lay)

    lay = Conv2D(pl2[0], pl2[1], use_bias=True, activation='relu',
                 padding='same',
                 strides=2)(lay)
    lay = BatchNormalization()(lay)
    lay = Dropout(drop)(lay)


    # Flatten
    lay = Flatten()(lay)

    lay = Dense(den1, use_bias=True, activation='relu')(lay)
    lay = BatchNormalization()(lay)

    lay = Dropout(drop)(lay)

    lay = Dense(NUM_LABELS, use_bias=True, name='logit')(lay)

    return lay

class DeotteConvPoolSparse1(MnistBase):
  """Deotte  with conv pool and sparsity for first convolution

  https://www.kaggle.com/cdeotte/how-to-choose-cnn-architecture-mnist"""
  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    cn1 = 32, (3, 3)
    pl1 = (2, 2)
    cn2 = 64, (3, 3)
    pl2 = (2, 2)
    den1 = 128
    drop = 0.4
    print('CNN {}: con:{} pl: {} con:{} pl:{} dense:{} drop:{:4.2f}'.format(
      type(self).__name__, cn1, pl1, cn2, pl2, den1, drop))

    if DEBUG: # print first 10 rows of first image in each batch
      f_ten = Lambda(
        lambda p: tf.Print(
          p[0], [p[1]], 'CNN image rows ', first_n=300,
          summarize=10))([image, util.tensor.LayerImgToStr()(f_ten)])

    # Conv 1 + pooling
    si_lay_1 = SparseInvConv2D(cn1[0], cn1[1], use_bias=False)(
      [f_ten, s_ten])
    _d_print(si_lay_1, 'MNIST first conv output')
    f_lay = BatchNormalization()(si_lay_1[0])
    lay = Activation('relu', name='relu-1-0')(f_lay)

    lay = Conv2D(cn1[0], cn1[1], use_bias=False, padding='same')(lay)
    lay = BatchNormalization()(lay)
    lay = Activation('relu', name='relu-1-1')(lay)

    lay = MaxPooling2D(pool_size=pl1)(lay)

    # Conv 2 + pooling
    lay = Conv2D(cn2[0], cn2[1], use_bias=False)(lay)
    lay = BatchNormalization()(lay)
    lay = Activation('relu', name='relu-2-0')(lay)

    lay = Conv2D(cn2[0], cn2[1], use_bias=False, padding='same')(lay)
    lay = BatchNormalization()(lay)
    lay = Activation('relu', name='relu-2-1')(lay)

    lay = MaxPooling2D(pool_size=pl1)(lay)

    # Flatten
    lay = Flatten()(lay)

    lay = Dense(den1, use_bias=True)(lay)
    lay = Activation('relu')(lay)

    lay = Dropout(drop)(lay)

    lay = Dense(NUM_LABELS, use_bias=True, name='logit')(lay)

    return lay
