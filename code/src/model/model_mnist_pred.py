## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>,
##                          Neil Shah <neilshah430@berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
CNN to classify MNIST prediction grids

Based off of LeNet-5 based off tensorflow example.
"""

from keras.layers import Input
from keras.layers import Dense, Dropout, Activation, Flatten
from keras.layers import Conv2D, MaxPooling2D
from keras.layers import Lambda

import tensorflow as tf

import data.set_mnist_pred # for SHAPE, NUM_LABELS
import model.model_base  # for OurModel
import util.tensor  # for LayerImgToStr

DEBUG = False

class MnistPredCNN(model.model_base.OurModel):
  """CNN to do prediction on MNIST predictions.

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
               img_size: int = data.set_mnist_pred.SHAPE[0],
               channels: int = data.set_mnist_pred.SHAPE[2],
               num_labels: int = data.set_mnist_pred.NUM_LABELS,
               cnn_name: str = 'LeNet-pred',
               save: bool = False,
               initial_weights_dir: str = None) -> None:
    # pylint: disable=too-many-arguments
    """Build the CNN from parameter arguments."""

    # Save parameters to file
    if save:
      with open(model.model_base._CNN_CONF, 'w') as conf_file:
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
    inputs = Input(shape=(img_size, img_size, channels))

    # Build the CNN
    if cnn_name == 'LeNet-pred': # Hacked down Le-Net5
      con1 = 64
      den1 = 1024
      drop = 0.5
      print('MnistPredCNN {}: con:{} dense:{} drop:{:4.2f}'.format(
        cnn_name, con1, den1, drop))

      if DEBUG: # print first 10 rows of first image in each batch
        inputs = Lambda(
          lambda p: tf.Print(
            p[0], [p[1]], 'CNN image rows ', first_n=300,
            summarize=10))([inputs, util.tensor.LayerImgToStr()(inputs)])

      # Conv 1 + pooling
      lay = Conv2D(con1, (2, 2), use_bias=True)(inputs)
      lay = Activation('relu')(lay)

      lay = MaxPooling2D(pool_size=(2, 2))(lay)

      # Flatten
      lay = Flatten()(lay)

      # Dense
      lay = Dense(den1, use_bias=True)(lay)
      lay = Activation('relu')(lay)

      lay = Dropout(drop)(lay)

      lay = Dense(num_labels, use_bias=True, name='logit')(lay)

    else:
      raise ValueError('Invalid MNISTPred model name', cnn_name)

    # Init parent
    super().__init__(initial_weights_dir, inputs=inputs, outputs=lay)

  def predict(self, data_in): # returns a function. returning a tensor...
    """Wrap model self(). Creating predictor function on that tensor data."""
    return self(data_in)
