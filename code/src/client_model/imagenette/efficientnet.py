## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""EfficientNet for Imagenette. New head on pretrained EfficientNet model."""

import numpy as np
import tensorflow as tf
from tensorflow.keras import applications, layers, models, optimizers
from tensorflow.keras.applications import imagenet_utils
import tensorflow_addons as tfa

from client_model.imagenette import NUM_LABELS, efficientnet_tf
from lib.util.tensor import debug_call

USE_OUR_EFF_NET = False
DROPOUT_RATE=0.2

DEBUG = True

@tf.function
def expected_data_preprocess(image: np.ndarray, label):
  """Process image: From [0 255] RGB ->BGR -> 0-center by channel for ImageNet

  Uses tf.keras.applications.imagenet_utils.preprocess_input(mode='caffe')
  - caffe: (starting from [0 255]) will convert the images from RGB to BGR,
          then will zero-center each color channel with respect to the
          ImageNet dataset, without scaling.
  """
  #image=tf.image.per_image_standardization(image) * 150 # 2ep -> 90% 30ep 93.4%
  image = imagenet_utils.preprocess_input(image, mode='caffe')
  return image, label

class EfficientNet(models.Model):
  """[image, sparsity] -> logit. Adds new top to pretrained model."""

  def mr_expected_data_preprocess(_self):
    return expected_data_preprocess

  def mr_suggested_optimizer(_self, batches_per_epoch):
    """Suggested optimizer is Adam."""
    opt = optimizers.Adam()
    print(f'Client optimizer: {opt.get_config()}', flush=True)
    return opt

  ############
  def __init__(self, input_size: int):
    """Add top to pretrained model. Pass input/output to parent.

    Arg: input_size is length of square image side. Channels = 3 is assumed.
    """
    print(f'{type(self).__module__}.{type(self).__name__}: input:{input_size}')

    input_shape = (input_size, input_size, 3)

    # Which internal EfficentNet class: TF's or our's
    if USE_OUR_EFF_NET:
      eff_class = efficientnet_tf.EfficientNetB1
    else:
      eff_class = applications.EfficientNetB1

    # Conv layers model
    conv_model = eff_class(include_top=False,
                           #weights=None,    # defaults to pre-trained
                           input_shape=input_shape)
    if DEBUG:
      conv_model.summary()

    # Conv image inputs from model
    f_in = conv_model.layers[0].input  # sparse model has two inputs

    # Sparse input: from our model or a dummy one
    if USE_OUR_EFF_NET:
      s_in = conv_model.get_layer('input_sparse').input
    else:
      s_in = layers.Input(shape=input_shape[:2] + (1,),
                          name='input_sparse')

    # Conv output of EfficientNet
    f_ten = conv_model.output

    # Fully connected top
    f_ten = layers.GlobalAveragePooling2D(name='avg_pool')(f_ten)

    f_ten = layers.Dropout(DROPOUT_RATE)(f_ten)
    f_ten = layers.Dense(NUM_LABELS)(f_ten)
    logits = f_ten

    super().__init__(inputs=[f_in, s_in], outputs=logits)

    # Save members. After parent constructor so create Functional Model.
    self.mr_conv_model = conv_model
    self.mr_input_shape = input_shape

  def mr_set_convs_trainable(self, level: int = 0):
    """Which conv's are trainable. 0-none, 1-top most, 2-all."""
    if level == 0:
      self.mr_conv_model.trainable = False
    elif level == 1:
      self.mr_conv_model.trainable = False
      # Train top conv only
      for layer in self.mr_conv_model.layers[-3:]:
        layer.trainable = True
    elif level == 2:
      self.mr_conv_model.trainable = True
    else:
      raise ValueError('invalid level', level)

  def get_config(self):
    config = {'input_size': self.mr_input_shape[0]}
    base_config = super().get_config()
    return dict(list(base_config.items()) + list(config.items()))
