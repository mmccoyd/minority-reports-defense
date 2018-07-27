## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Crude CNN to classify 7x7 TinyMNIST as small/fast debug tool.

Hacked down LeNet-5 based off tensorflow example.
"""

from keras.layers import Input
from keras.layers import Dense, Dropout, Activation, Flatten
from keras.layers import MaxPooling2D
from keras.layers import Lambda

import tensorflow as tf

from mods_keras.convolutional import SparseInvConv2D

import data.set_mnist_tiny # for SHAPE, NUM_LABELS
import model.model_base  # for OurModel
import model  # for _CNN_CONF
import util.tensor  # for LayerImgToStr

DEBUG = False

class MnistTinyCNN(model.model_base.OurModel):
  """Crude Tiny MNIST prediction CNN, for debugging.

  Properties image_size, num_channels, num_labels are needed for Carlini attack.

  Inputs: [image, sparsity].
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
               img_size: int = data.set_mnist_tiny.SHAPE[0],
               channels: int = data.set_mnist_tiny.SHAPE[2],
               num_labels: int = data.set_mnist_tiny.NUM_LABELS,
               cnn_name: str = 'LeNet-hack',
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
    if cnn_name == 'LeNet-hack': # Hacked down Le-Net5
      con1 = 64
      den1 = 1024
      drop = 0.5
      print('TinyMnistCNN {}: con:{} dense:{} drop:{:4.2f}'.format(
        cnn_name, con1, den1, drop))

      if DEBUG: # print first 10 rows of first image in each batch
        image = Lambda(
          lambda p: tf.Print(
            p[0], [p[1]], 'CNN image rows ', first_n=300,
            summarize=10))([image, util.tensor.LayerImgToStr()(image)])

      si_lay = SparseInvConv2D(con1, (2, 2), use_bias=True)([image, sparsity])
      f_lay = Activation('relu', name='relu-1')(si_lay[0])

      f_lay = MaxPooling2D(pool_size=(2, 2))(f_lay)
      s_lay = MaxPooling2D(pool_size=(2, 2))(si_lay[1])  # never use

      f_lay = Flatten()(f_lay)
      s_lay = Flatten()(s_lay)  # never use

      lay = Dense(1024, use_bias=True)(f_lay)
      lay = Activation('relu', name='relu-2')(lay)

      lay = Dropout(drop)(lay)

      lay = Dense(num_labels, use_bias=True, name='logit')(lay)

    else:
      raise ValueError('Invalid TinyMNIST model name', cnn_name)

    # Init parent
    super().__init__(initial_weights_dir, inputs=[image, sparsity], outputs=lay)

  def predict(self, data_in): # returns a function. returning a tensor...
    """Wrap model self(). Creating predictor function on that tensor data."""
    return self(data_in)
