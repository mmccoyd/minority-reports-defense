## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Keras based (E)MNIST CNNs.

Two CNNs:
 'BN' is keras example model but with dropout changed to BatchNormalization.
 'LeNet' is LeNet-5 type tensorflow example one.
"""

from keras.layers import Input
from keras.layers import Dense, Dropout, Activation, Flatten
from keras.layers import Conv2D, MaxPooling2D
from keras.layers import Lambda
from keras.layers import BatchNormalization

import tensorflow as tf

from mods_keras.convolutional import SparseInvConv2D

import data.set_mnist  # for SHAPE, NUM_LABELS
import model.model_base  # for OurModel
import model  # for _CNN_CONF
import util.tensor  # for LayerImgToStr
from util.tensor import _d_print

DEBUG = False

NORMALIZATION_AXIS = 3   # The Channel axis, for batch normalization

class MnistCNN(model.model_base.OurModel):
  """Prediction CNN.

  Properties image_size, num_channels, num_labels are needed for Carlini attack.
  """
  # pylint: disable=too-few-public-methods

  @classmethod
  def fromconfigfile(cls, cfg_file_obj):
    """Build the CNN from config file."""
    with cfg_file_obj as conf_file:
      line = conf_file.readline().split(' ')
    (img_size, channels, num_labels, cnn_name) = line
    return cls(int(img_size), int(channels), int(num_labels), cnn_name)

  def __init__(self,
               img_size: int = data.set_mnist.SHAPE[0],
               channels: int = data.set_mnist.SHAPE[2],
               num_labels: int = data.set_mnist.NUM_LABELS,
               cnn_name: str = 'BN',
               save: bool = False,
               initial_weights_dir: str = None) -> None:
    # pylint: disable=too-many-arguments
    """Build the CNN from parameter arguments."""

    # Save parameters to file
    if save:
      with open(model._CNN_CONF, 'w') as conf_file:
        conf_file.write("{} {} {} {}".format(
          img_size, channels, num_labels, cnn_name))

    # Save properties needed by Carlini attack.
    self.image_size = img_size
    self.num_channels = channels
    self.num_labels = num_labels
    # Helper properties
    self.inputshape = (img_size, img_size, channels)
    self.cnn_name = cnn_name

    # Inputs
    image = Input(shape=(img_size, img_size, channels), name='image',)
    sparsity = Input(shape=(img_size, img_size, 1), name='sparsity',)

    # Build the CNN
    if cnn_name == 'BN': # Keras MNIST CNN + BatchNormal   not 2x Dropout
      # For EMNIST
      # initially used keras.optimizers.Adadelta() with this
      con1 = 32
      con2 = 64
      den1 = 128
      print('CNN {}: con:{} BN con:{} BN dense:{} BN BN'.format(
        cnn_name, con1, con2, den1))

      lay = Conv2D(con1, (3, 3), use_bias=False)(inputs)
      lay = BatchNormalization(axis=NORMALIZATION_AXIS)(lay)
      lay = Activation('relu', name='relu-1')(lay)

      lay = Conv2D(con2, (3, 3), use_bias=False)(lay)
      lay = BatchNormalization(axis=NORMALIZATION_AXIS)(lay)
      lay = Activation('relu', name='relu-2')(lay)

      lay = MaxPooling2D(pool_size=(2, 2))(lay)
      lay = Flatten()(lay)

      lay = Dense(den1, use_bias=False)(lay)
      lay = BatchNormalization(axis=1)(lay)
      lay = Activation('relu', name='relu-3')(lay)

      lay = Dense(num_labels, use_bias=False)(lay)
      lay = BatchNormalization(axis=1, name='logit')(lay)

    elif cnn_name == 'LeNet': # Tensorflow tutorial MNIST CNN aka LeNet-5
      # For MNIST
      # initially used keras.optimizers.Adam(lr=1e-4) with this
      con1 = 32
      con2 = 64
      den1 = 1024
      drop = 0.5
      print('CNN {}: con:{} con:{} dense:{} drop:{:4.2f}'.format(
        cnn_name, con1, con2, den1, drop))

      if DEBUG: # print first 10 rows of first image in each batch
        image = Lambda(
          lambda p: tf.Print(
            p[0], [p[1]], 'CNN image rows ', first_n=300,
            summarize=10))([image, util.tensor.LayerImgToStr()(image)])

      # Conv 1 + pooling
      si_lay = SparseInvConv2D(con1, (5, 5), use_bias=True)([image, sparsity])
      _d_print(si_lay, 'MNIST first conv output')
      f_lay = Activation('relu')(si_lay[0])

      f_lay = MaxPooling2D(pool_size=(2, 2))(f_lay)
      s_lay = MaxPooling2D(pool_size=(2, 2))(si_lay[1])
      _d_print(f_lay, 'MNIST feature maxpool output')
      _d_print(s_lay, 'MNIST sparsity maxpool output')

      # Conv 2 + pooling
      si_lay_2 = SparseInvConv2D(con2, (5, 5), use_bias=True)([f_lay, s_lay])
      _d_print(si_lay_2, 'MNIST second conv output')
      f_lay = Activation('relu')(si_lay_2[0])

      f_lay = MaxPooling2D(pool_size=(2, 2))(f_lay)
      s_lay = MaxPooling2D(pool_size=(2, 2))(si_lay_2[1]) # not use

      # Flatten
      lay = Flatten()(f_lay)

      lay = Dense(den1, use_bias=True)(lay)
      lay = Activation('relu')(lay)

      lay = Dropout(drop)(lay)

      lay = Dense(num_labels, use_bias=True, name='logit')(lay)

    else:
      assert False, cnn_name

    # Init parent
    super().__init__(initial_weights_dir, inputs=[image, sparsity], outputs=lay)

  def predict(self, data_in): # returns a function. returning a tensor...
    """Wrap model self(). Creating predictor function on that tensor data."""
    return self(data_in)
