## Copyright (C) 2017, 2018, 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
TinyMNIST CNN. TinyMNIST is 7x7 as small/fast debug tool.

Hacked down LeNet-5 based off tensorflow example.
"""

import os

import tensorflow as tf
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.models import Model

from tensorflow.keras.layers import Conv2D



from layer.spa_conv_v4 import SpaConv2D
import model.model_base  # for OurModel
import util.tensor  # for LayerImgToStr

INPUT_SHAPE = (7, 7, 1) #data.set_mnist_tiny.SHAPE
NUM_LABELS = 10 # data.set_mnist_tiny.NUM_LABELS,

DEBUG = False


class MnistTinyBase(model.model_base.OurModel):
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
    self.image_shape = INPUT_SHAPE
    self.num_labels = NUM_LABELS

    # Inputs
    place_image = Input(shape=INPUT_SHAPE, name='image',)
    place_sparsity = Input(shape=INPUT_SHAPE, name='sparsity',)

    lay_logit = self._create(place_image, place_sparsity)

    inner_model = Model(inputs=[place_image, place_sparsity], outputs=lay_logit)
    print('\n\n inner_model')
    inner_model.summary(line_length=120, positions=[.33, .66, .75, 1.])
    inner_layer = inner_model([place_image, place_sparsity])

    soft_max = Activation('softmax', name='softmax')(inner_layer)

    super().__init__(inputs=[place_image, place_sparsity], outputs=soft_max)

    self.inner_model = inner_model

class LeNet(MnistTinyBase):
  """Crude Tiny MNIST prediction CNN, for debugging."""
  # pylint: disable=too-few-public-methods

  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    # Hacked down Le-Net5
    con1 = 64
    den1 = 1024
    drop = 0.5
    print('CNN {}: con:{} dense:{} drop:{:4.2f}'.format(
       type(self).__name__, con1, den1, drop))

    f_ten, s_ten = SpaConv2D(con1, (2, 2), use_bias=True)([f_ten, s_ten])
    f_ten = Activation('relu', name='relu-1')(f_ten)

    f_ten = MaxPooling2D(pool_size=(2, 2))(f_ten)
    s_ten = MaxPooling2D(pool_size=(2, 2))(s_ten)  # never use

    f_ten = Flatten()(f_ten)
    s_ten = Flatten()(s_ten)  # never use

    f_ten = Dense(1024, use_bias=True)(f_ten)
    f_ten = Activation('relu', name='relu-2')(f_ten)

    f_ten = Dropout(drop)(f_ten)

    f_ten = Dense(NUM_LABELS, use_bias=True, name='logit')(f_ten)

    return f_ten
