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

#from layer.sparse_conv import SpaConv2D
import model.model_base  # for OurModel
import util.tensor  # for LayerImgToStr, _d_print

_d_print = util.tensor._d_print

DEBUG = False

INPUT_SHAPE = (28, 28, 1) #data.set_mnist.SHAPE
NUM_LABELS = 10 # data.set_mnist.NUM_LABELS,

class FashionBase(model.model_base.OurModel):
  """Base class for fashion prediction CNN (eventualy others also).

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
    """Builds model."""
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

    if DEBUG: # print first 10 rows of first image in each batch
      place_image = Lambda(
        lambda p: tf.Print(
          p[0], [p[1]], 'CNN image rows ', first_n=300,
          summarize=10))([place_image, util.tensor.LayerImgToStr()(
            place_image)])

    lay_logit = self._create(place_image, place_sparsity)

    inner_model = Model(inputs=[place_image, place_sparsity], outputs=lay_logit)
    print('\n\n inner_model')
    inner_model.summary()
    inner_layer = inner_model([place_image, place_sparsity])

    soft_max = Activation('softmax', name='softmax')(inner_layer)

    super().__init__(inputs=[place_image, place_sparsity], outputs=soft_max)


class Deotte(FashionBase):
  """Two double-convs, conv-pooling, batch norm, drop out. No sparsity."""
  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    #copy of https://www.kaggle.com/cdeotte/how-to-choose-cnn-architecture-mnist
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
    #https://www.kaggle.com/cdeotte/how-to-choose-cnn-architecture-mnist
    # For MNIST fashion  - copy of one for MNIST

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
      f_ten, s_ten = SparseInvConv2D(cn1[0], cn1[1])([f_ten, s_ten])
      #f_ten, s_ten = SpaConv2D(cn1[0], cn1[1],
      #                         name='C1-{sub}'.format(sub=sub))(
      #                           [f_ten, s_ten])
      _d_print(f_ten, 'FASHION first conv out {sub}'.format(sub=sub))
      _d_print(s_ten, 'FASHION first conv out {sub}'.format(sub=sub))
      f_ten = Activation('relu', name='relu-1-{sub}'.format(sub=sub))(f_ten)
      f_ten = BatchNormalization()(f_ten)

    # Pool 1
    f_ten, _s_ten = SparseInvConv2D(pl1[0], pl1[1], padding='same', strides=2)(
      [f_ten, s_ten])
    #f_ten, _s_ten = SpaConv2D(pl1[0], pl1[1], padding='same', strides=2)(
    #  [f_ten, s_ten])
    _d_print(f_ten, 'FASHION first poll conv out')
    _d_print(_s_ten, 'FASHION first poll conv out IGNORED')
    f_ten = Activation('relu', name='relu-1-p')(f_ten)
    f_ten = BatchNormalization()(f_ten)
    f_ten = Dropout(drop)(f_ten)
    s_ten = MaxPooling2D(pool_size=(2, 2))(s_ten)
    _d_print(s_ten, 'FASHION first pool conv out REAL')

    # Conv 2.1 and 2.2
    for sub in [1, 2]:
      f_ten, s_ten = SparseInvConv2D(cn2[0], cn2[1])([f_ten, s_ten])
      _d_print(f_ten, 'FASHION second conv out {sub}'.format(sub=sub))
      _d_print(s_ten, 'FASION second conv out {sub}'.format(sub=sub))
      f_ten = Activation('relu', name='relu-2-{sub}'.format(sub=sub))(f_ten)
      f_ten = BatchNormalization()(f_ten)

    # Pool 2
    f_ten, _ = SparseInvConv2D(pl2[0], pl2[1], padding='same', strides=2)(
      [f_ten, s_ten])
    _d_print(f_ten, 'FASHION second poll conv out')
    _d_print(_, 'FASHION second poll conv out IGNORED')
    f_ten = Activation('relu', name='relu-2-p')(f_ten)
    f_ten = BatchNormalization()(f_ten)
    f_ten = Dropout(drop)(f_ten)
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
