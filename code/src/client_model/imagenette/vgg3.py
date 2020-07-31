## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""VGG16 using pretrained conv layers from keras.applications. Non-sparse."""

import numpy as np
import tensorflow as tf
from tensorflow.keras import applications, layers, models, optimizers

from client_model.imagenette import NUM_LABELS
from lib.util.tensor import debug_call

DROPOUT_RATE=0.2

DEBUG = True

@tf.function
def expected_data_preprocess(image: np.ndarray, label):
  """Process image: /255.  -> [0, 1]."""
  image = tf.cast(image, tf.float32)
  image = image / 255.   # TODO should this just call imagenet_utils?
  return image, label

class VGG16(models.Model):
  """[image, sparsity] -> logit. Adds new top to pretrained model."""
  _last_conv_layers = ['block5_conv1', 'block5_conv2', 'block5_conv3']

  def mr_expected_data_preprocess(_self):
    return expected_data_preprocess

  def mr_suggested_optimizer(_self, batches_per_epoch):
    """Suggested optimizer is Adam."""
    return optimizers.Adam()

  def __init__(self, input_size: int):
    """Add top to pretrained model. Pass input/output to parent.

    Arg: input_size is length of square image side. Channels = 3 is assumed.
    """
    print(f'{type(self).__module__}.{type(self).__name__}: input:{input_size}')
    # Parse args
    input_shape = (input_size, input_size, 3)

    # Conv layers model
    conv_model = applications.VGG16(include_top=False,
                                    #weights=None,  # defaults to pre-trained
                                    input_shape=input_shape)
    if DEBUG:
      conv_model.summary()

    # Inputs: Image input from conv model, sparse input (dummy)
    f_in = conv_model.input
    s_in = layers.Input(shape=input_shape[:2] + (1,),
                        name='input_sparse')

    # Conv model output grid
    f_ten = conv_model.output

    # Add connected top
    f_ten = layers.GlobalAveragePooling2D(name='avg_pool')(f_ten)
    f_ten = layers.Dropout(DROPOUT_RATE)(f_ten)

    # Output
    logits = layers.Dense(NUM_LABELS)(f_ten)

    super().__init__(inputs=[f_in, s_in], outputs=logits)

    # Save members (once have Functional parent)
    self.mr_conv_model = conv_model
    self.mr_input_shape = input_shape

  def mr_set_convs_trainable(self, level: int = 0):
    """Which conv's are trainable. 0-none, 1-top most, 2-all."""
    if level == 0:
      self.mr_conv_model.trainable = False
    elif level == 1:
      self.mr_conv_model.trainable = False
      for layer in self._last_conv_layers[-1:]:
        self.mr_conv_model.get_layer(layer).trainable = True
    elif level == 2:
      self.mr_conv_model.trainable = True
    else:
      raise ValueError('invalid level', level)

  def get_config(self):
    config = {'input_size': self.mr_input_shape[0]}
    base_config = super().get_config()
    return dict(list(base_config.items()) + list(config.items()))
