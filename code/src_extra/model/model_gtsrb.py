## Copyright (C) 2017, 2018, 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>,
##                     Xinyu Liu <xinyuliu@berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Keras based GTSRB CNN.

Presented in the paper:
A Committee of Neural Networks for Traffic Sign Classification., 2011
Dan Ciresan, Uele Meier, Jonathan Masci, Jurgen Schmiduber

Changed tanh to relu.

Subclasses:
* GTSRB
* GtsrbSparse
"""

import os

from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Lambda
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.models import Model

import tensorflow as tf

#from mods_keras.convolutional import SparseInvConv2D

from lib.layer.spa_conv_v5 import SpaConv2D
import model.model_base  # for OurModel
import lib.util.tensor  # for LayerImgToStr, _d_print

_d_print = lib.util.tensor._d_print

DEBUG = False

INPUT_SHAPE = (48, 48, 3) #data.set_gtsrb.SHAPE
NUM_LABELS = 43 # data.set_gtsrb.NUM_LABELS,

class GtsrbBase(model.model_base.OurModel):
  """GTSRB CNN."""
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
    self.image_shape = INPUT_SHAPE
    self.num_labels = NUM_LABELS

    # Inputs
    place_image = Input(shape=INPUT_SHAPE, name='image',)
    place_sparsity = Input(shape=INPUT_SHAPE[:2] + (1,), name='sparsity',)

    if DEBUG: # print first 10 rows of first image in each batch
      place_image = Lambda(
        lambda p: tf.Print(
          p[0], [p[1]], 'CNN image rows ', first_n=300,
          summarize=10))([place_image, lib.util.tensor.LayerImgToStr()(
            place_image)])

    lay_logit = self._create(place_image, place_sparsity)

    inner_model = Model(inputs=[place_image, place_sparsity], outputs=lay_logit)
    print('\n\n inner_model')
    inner_model.summary()
    inner_layer = inner_model([place_image, place_sparsity])

    soft_max = Activation('softmax', name='softmax')(inner_layer)

    super().__init__(inputs=[place_image, place_sparsity], outputs=soft_max)

    self.inner_model = inner_model

class GTSRB(GtsrbBase):
  """."""
  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    con1 = 100
    con2 = 150
    con3 = 250
    den1 = 200
    drop = 0.5
    print('CNN {}: con {} con {} con {} dense {} drop {}'.format(
      type(self).__name__, con1, con2, con3, den1, drop))

    # Conv 1 + pooling
    si_lay = SpaConv2D(con1, (3, 3), use_bias=True)([f_ten, s_ten])
    _d_print(si_lay, 'GTSRB first conv output')
    f_lay = Activation('relu')(si_lay[0])

    f_lay = MaxPooling2D(pool_size=(2, 2))(f_lay)
    s_lay = MaxPooling2D(pool_size=(2, 2))(si_lay[1])
    _d_print(f_lay, 'GTSRB feature maxpool output')
    _d_print(s_lay, 'GTSRB sparsity maxpool output')


    # Conv 2 + pooling
    si_lay_2 = SpaConv2D(con2, (4, 4), use_bias=True)([f_lay, s_lay])
    _d_print(si_lay_2, 'GTSRB second conv output')
    f_lay = Activation('relu')(si_lay_2[0])

    f_lay = MaxPooling2D(pool_size=(2, 2))(f_lay)
    s_lay = MaxPooling2D(pool_size=(2, 2))(si_lay_2[1]) # not use
    _d_print(f_lay, 'GTSRB feature maxpool output')
    _d_print(s_lay, 'GTSRB sparsity maxpool output')


    # Conv 3 + pooling
    f_lay = Conv2D(con3, (3, 3), use_bias=True)(f_lay)
    _d_print(f_lay, 'GTSRB third conv output')
    f_lay = Activation('relu')(f_lay)

    f_lay = MaxPooling2D(pool_size=(2, 2))(f_lay)
    _d_print(f_lay, 'GTSRB third maxpool output')


    # Flatten
    lay = Flatten()(f_lay)

    lay = Dense(den1, use_bias=True)(lay)
    lay = Activation('relu')(lay)
    lay = Dropout(drop)(lay)

    # Dense
    lay = Dense(NUM_LABELS, use_bias=True)(lay)
    lay = Activation('relu')(lay)

    return lay


class GtsrbSparse(GtsrbBase):
  """."""
  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    con1 = 120 #100
    con2 = 180 #150
    con3 = 280 #250
    den1 = 250 #200
    print('CNN {}: con {} con {} con {} dense {}'.format(
      type(self).__name__, con1, con2, con3, den1))

    # Conv 1 + pooling
    si_lay_1 = SpaConv2D(con1, (3, 3), use_bias=False)([f_ten, s_ten])
    _d_print(si_lay_1, 'GTSRB conv1 output')
    f_lay = BatchNormalization()(si_lay_1[0])
    f_lay = Activation('relu')(f_lay)

    f_lay = MaxPooling2D(pool_size=(2, 2))(f_lay)
    s_lay = MaxPooling2D(pool_size=(2, 2))(si_lay_1[1])
    _d_print(f_lay, 'GTSRB maxpool1 feature output')
    _d_print(s_lay, 'GTSRB maxpool1 sparsity output')


    # Conv 2 + pooling
    si_lay_2 = SpaConv2D(con2, (4, 4), use_bias=False)([f_lay, s_lay])
    _d_print(si_lay_2, 'GTSRB conv2 output')
    f_lay = BatchNormalization()(si_lay_2[0])
    f_lay = Activation('relu')(f_lay)

    f_lay = MaxPooling2D(pool_size=(2, 2))(f_lay)
    s_lay = MaxPooling2D(pool_size=(2, 2))(si_lay_2[1])
    _d_print(f_lay, 'GTSRB maxpool2 feature output')
    _d_print(s_lay, 'GTSRB maxpool2 sparsity output')


    # Conv 3 + pooling
    si_lay_3 = SpaConv2D(con3, (3, 3), use_bias=False)([f_lay, s_lay])
    _d_print(si_lay_3, 'GTSRB conv3 output')
    f_lay = BatchNormalization()(si_lay_3[0])
    f_lay = Activation('relu')(f_lay)

    f_lay = MaxPooling2D(pool_size=(2, 2))(f_lay)
    s_lay = MaxPooling2D(pool_size=(2, 2))(si_lay_3[1]) # Not use
    _d_print(f_lay, 'GTSRB maxpool3 feature output')


    # Flatten
    f_lay = Flatten()(f_lay)

    lay = Dense(den1, use_bias=False)(f_lay)
    lay = BatchNormalization()(lay)
    lay = Activation('relu')(lay)

    # Dense
    lay = Dense(NUM_LABELS, use_bias=True)(lay)
    lay = Activation('relu')(lay)

    return lay
