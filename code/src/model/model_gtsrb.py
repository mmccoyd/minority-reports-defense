## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>,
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
"""

import os

from keras.layers import Input
from keras.layers import Dense, Dropout, Activation, Flatten
from keras.layers import Conv2D, MaxPooling2D
from keras.layers import Lambda
from keras.layers import BatchNormalization

import tensorflow as tf

from mods_keras.convolutional import SparseInvConv2D

import data.set_gtsrb  # for SHAPE, NUM_LABELS
import model.model_base  # for OurModel
import util.tensor  # for LayerImgToStr, _d_print

_d_print = util.tensor._d_print

NORMALIZATION_AXIS = 3   # The Channel axis, for batch normalization
NORMALIZATION_AXIS_DENSE = 1   # The Channel axis, for batch normalization

DEBUG = False

class GtsrbCNN(model.model_base.OurModel):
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
               img_size: int = data.set_gtsrb.SHAPE[0],
               channels: int = data.set_gtsrb.SHAPE[2],
               num_labels: int = data.set_gtsrb.NUM_LABELS,
               cnn_name: str = 'gtsrb_cnn_sparse',
               save: bool = False, # save a config file
               store_base: str = None, # to save config file
               ):
    """Build the CNN, CNN or MLP from parameter arguments."""

    # Save parameters to file
    if save:
      with open(os.path.join(store_base, model.model_base._CNN_CONF),
                'w') as conf_file:
        conf_file.write("{} {} {} {}".format(
          img_size, channels, num_labels, cnn_name))

    # Helper properties
    self.inputshape = (img_size, img_size, channels)
    self.cnn_name = cnn_name

    # Inputs
    image = Input(shape=(img_size, img_size, channels), name='image',)
    sparsity = Input(shape=(img_size, img_size, 1), name='sparsity',)

    if DEBUG: # print first 10 rows of first image in each batch
      image = Lambda(
        lambda p: tf.Print(
          p[0], [p[1]], 'CNN image rows ', first_n=300,
          summarize=10))([image, util.tensor.LayerImgToStr()(image)])

    # Build the CNN
    if cnn_name == 'gtsrb_cnn':
      con1 = 100
      con2 = 150
      con3 = 250
      den1 = 200
      drop = 0.5
      print('CNN {}: con {} con {} con {} dense {} drop {}'.format(
        cnn_name, con1, con2, con3, den1, drop))

      # Conv 1 + pooling
      si_lay = SparseInvConv2D(con1, (3, 3), use_bias=True)([image, sparsity])
      _d_print(si_lay, 'GTSRB first conv output')
      f_lay = Activation('relu')(si_lay[0])

      f_lay = MaxPooling2D(pool_size=(2, 2))(f_lay)
      s_lay = MaxPooling2D(pool_size=(2, 2))(si_lay[1])
      _d_print(f_lay, 'GTSRB feature maxpool output')
      _d_print(s_lay, 'GTSRB sparsity maxpool output')


      # Conv 2 + pooling
      si_lay_2 = SparseInvConv2D(con2, (4, 4), use_bias=True)([f_lay, s_lay])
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
      lay = Dense(num_labels, use_bias=True)(lay)
      lay = Activation('relu')(lay)

    elif cnn_name == 'gtsrb_cnn_sparse':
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
      f_lay = BatchNormalization(axis=NORMALIZATION_AXIS)(si_lay_1[0])
      f_lay = Activation('relu')(f_lay)

      f_lay = MaxPooling2D(pool_size=(2, 2))(f_lay)
      s_lay = MaxPooling2D(pool_size=(2, 2))(si_lay_1[1])
      _d_print(f_lay, 'GTSRB maxpool1 feature output')
      _d_print(s_lay, 'GTSRB maxpool1 sparsity output')


      # Conv 2 + pooling
      si_lay_2 = SparseInvConv2D(con2, (4, 4), use_bias=False)([f_lay, s_lay])
      _d_print(si_lay_2, 'GTSRB conv2 output')
      f_lay = BatchNormalization(axis=NORMALIZATION_AXIS)(si_lay_2[0])
      f_lay = Activation('relu')(f_lay)

      f_lay = MaxPooling2D(pool_size=(2, 2))(f_lay)
      s_lay = MaxPooling2D(pool_size=(2, 2))(si_lay_2[1])
      _d_print(f_lay, 'GTSRB maxpool2 feature output')
      _d_print(s_lay, 'GTSRB maxpool2 sparsity output')


      # Conv 3 + pooling
      si_lay_3 = SparseInvConv2D(con3, (3, 3), use_bias=False)([f_lay, s_lay])
      _d_print(si_lay_3, 'GTSRB conv3 output')
      f_lay = BatchNormalization(axis=NORMALIZATION_AXIS)(si_lay_3[0])
      f_lay = Activation('relu')(f_lay)

      f_lay = MaxPooling2D(pool_size=(2, 2))(f_lay)
      s_lay = MaxPooling2D(pool_size=(2, 2))(si_lay_3[1]) # Not use
      _d_print(f_lay, 'GTSRB maxpool3 feature output')


      # Flatten
      f_lay = Flatten()(f_lay)

      lay = Dense(den1, use_bias=False)(f_lay)
      lay = BatchNormalization(axis=NORMALIZATION_AXIS_DENSE)(lay)
      lay = Activation('relu')(lay)

      # Dense
      lay = Dense(num_labels, use_bias=True)(lay)
      lay = Activation('relu')(lay)

    else:
      assert False, cnn_name

    # Init parent
    super(GtsrbCNN, self).__init__(inputs=[image, sparsity], outputs=lay)
