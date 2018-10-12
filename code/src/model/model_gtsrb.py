## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>,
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

from keras.layers import Input
from keras.layers import Dense, Dropout, Activation, Flatten
from keras.layers import Conv2D, MaxPooling2D
from keras.layers import Lambda

import tensorflow as tf

from mods_keras.convolutional import SparseInvConv2D

from config import GTSRB_CONF_FILE, GTSRB_CNN_NAME

import data.set_gtsrb  # for SHAPE, NUM_LABELS
import model.model_base  # for OurModel
import util.tensor  # for LayerImgToStr
from util.tensor import _d_print

DEBUG = False

class GtsrbCNN(model.model_base.OurModel):
  """GTSRB CNN.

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
               img_size: int = data.set_gtsrb.SHAPE[0],
               channels: int = data.set_gtsrb.SHAPE[2],
               num_labels: int = data.set_gtsrb.NUM_LABELS,
               cnn_name: str = GTSRB_CNN_NAME,
               save: bool = False,
               initial_weights_dir: str = None):
    """Build the CNN, CNN or MLP from parameter arguments."""

    # Save parameters to file
    if save:
      with open(GTSRB_CONF_FILE, 'w') as conf_file:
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
    if cnn_name == GTSRB_CNN_NAME:
      con1 = 100
      con2 = 150
      con3 = 250
      den1 = 200
      print('CNN {}: con {} con {} con {} dense {}'.format(
        cnn_name, con1, con2, con3, den1))

      if DEBUG: # print first 10 rows of first image in each batch
        image = Lambda(
          lambda p: tf.Print(
            p[0], [p[1]], 'CNN image rows ', first_n=300,
            summarize=10))([image, util.tensor.LayerImgToStr()(image)])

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

      lay = Dense(num_labels, use_bias=True)(lay)
      lay = Activation('relu')(lay)

    else:
      assert False, cnn_name

    # Init parent
    super(GtsrbCNN, self).__init__(initial_weights_dir,
                                   inputs=[image, sparsity], outputs=lay)

  def predict(self, data_in): # returns a function. returning a tensor...
    """Wrap model self(). Creating predictor function on that tensor data."""
    return self(data_in)
