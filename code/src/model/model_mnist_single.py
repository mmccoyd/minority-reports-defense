## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Simple model takes image, not (image, sparse). For debuging."""

import os

import tensorflow as tf
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.models import Model

import model.model_base  # for OurModel
import util.tensor  # for LayerImgToStr, _d_print

INPUT_SHAPE = (28, 28, 1) #data.set_mnist.SHAPE
NUM_LABELS = 10 # data.set_mnist.NUM_LABELS,

DEBUG = False

class MnistBaseSingle(model.model_base.OurModel):
  """Base class for MNIST prediction CNN. Taking image, not (image, sparse).

  Handles save location issues. Children define layer logic."""
  # pylint: disable=too-few-public-methods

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
        conf_file.write(
            f'{INPUT_SHAPE} {NUM_LABELS} {type(self).__name__}')

    # Helper properties
    self.image_shape = INPUT_SHAPE
    self.num_labels = NUM_LABELS

    # Inputs
    self.place_image = Input(shape=INPUT_SHAPE, name='image',)

    # Layer chain output tensor (logit)
    self.logit_ten = self._create(self.place_image)

    # Inner model (logit) and its output tensor  (same as logit layer's)
    inner_model = Model(inputs=[self.place_image], outputs=self.logit_ten)
    logit_ten_2 = inner_model([self.place_image])

    # Outer model (softmax)
    soft_max = Activation('softmax', name='softmax')(logit_ten_2)
    super().__init__(inputs=[self.place_image], outputs=soft_max)

    # Helper access
    self.inner_model = inner_model  # does not like this before super()

    inner_model.image_shape = INPUT_SHAPE
    inner_model.image_size = INPUT_SHAPE[0]
    inner_model.num_channels = INPUT_SHAPE[-1]
    inner_model.num_labels = NUM_LABELS

    #print('\n\n inner_model')
    #inner_model.summary(line_length=120, positions=[.33, .66, .75, 1.])

class BatchNormSingle(MnistBaseSingle):
  """Keras MNIST CNN + BatchNormal   not 2x Dropout"""
  def _create(self, f_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    con1 = 32
    con2 = 64
    den1 = 128
    print('CNN {}: con:{} BN con:{} BN dense:{} BN BN'.format(
      type(self).__name__, con1, con2, den1))

    f_ten = Conv2D(con1, (3, 3), use_bias=False)(f_ten)
    #f_ten = BatchNormalization()(f_ten)
    f_ten = Activation('relu', name='relu-1')(f_ten)

    f_ten = Conv2D(con2, (3, 3), use_bias=False)(f_ten)
    #f_ten = BatchNormalization()(f_ten)
    f_ten = Activation('relu', name='relu-2')(f_ten)

    f_ten = MaxPooling2D(pool_size=(2, 2))(f_ten)
    f_ten = Flatten()(f_ten)

    f_ten = Dense(den1, use_bias=False)(f_ten)
    #f_ten = BatchNormalization(axis=1)(f_ten)
    f_ten = Activation('relu', name='relu-3')(f_ten)

    f_ten = Dense(NUM_LABELS, use_bias=False)(f_ten)
    #f_ten = BatchNormalization(axis=1, name='logit')(f_ten)

    return f_ten
