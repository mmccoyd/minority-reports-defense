## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Lower layers of VGG16-BN."""

import numpy as np
import tensorflow as tf
import tensorflow.keras as keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import LearningRateScheduler

from client_model import SpaConv2D
import client_model.imagenette
import lib.util.tensor as tensor # for LayerImgToStr, _d_print

_d_print = tensor._d_print

"""
TODO
  NO remove bias in Conv2d before train
     convert to padding=1
"""

DEBUG = True

# Filter sizes of convolutions
FILT1 = 64
FILT2 = 128
FILT3 = 256
FILT4 = 512
FILT5 = 512

NETTE_DIR = '../../results/nette'  # Dir vgg trimed down to nette size
NETTE_WT = '../../results/nette_wt/save.tf'  # vgg trimed down to nette size

def make_sub(f_ten, s_ten, batch, num, filters):
  """VGG-16-BN PyTorch pretrained layer style."""
  for sub in range(1, num+1):
    f_ten = layers.ZeroPadding2D(name=f'Zero-{batch}-{sub}')(f_ten)
    s_ten = layers.ZeroPadding2D(name=f'Zero-S-{batch}-{sub}')(s_ten)
    f_ten, s_ten = SpaConv2D(
      filters, (3, 3),
      use_bias=True,  # We mirror PyTorch which does this
      name=f'Conv-{batch}-{sub}')([f_ten, s_ten])
    f_ten = layers.BatchNormalization(name=f'Bn-{batch}-{sub}')(f_ten)
    f_ten = layers.Activation('relu', name=f'Ac-{batch}-{sub}')(f_ten)

  f_ten = layers.MaxPooling2D(pool_size=2)(f_ten)
  s_ten = layers.MaxPooling2D(pool_size=2)(s_ten)

  return f_ten, s_ten

def make_conv(f_ten, s_ten):
  """Make convolutional layers of VGG-16-BN."""
  f_ten, s_ten = make_sub(f_ten, s_ten, 1, 2, FILT1)
  f_ten, s_ten = make_sub(f_ten, s_ten, 2, 2, FILT2)
  f_ten, s_ten = make_sub(f_ten, s_ten, 3, 3, FILT3)
  f_ten, s_ten = make_sub(f_ten, s_ten, 4, 3, FILT4)
  f_ten, s_ten = make_sub(f_ten, s_ten, 5, 3, FILT5)
  return f_ten, s_ten

class VggFull(client_model.imagenette.ImagenetteBase):
  """VGG16 with BN Full arch matching PyTorch pretrained model.
  """
  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    print('CNN {}'.format(type(self).__name__))
    den = 4096
    out = 1000

    # Convolutional layers
    f_ten, s_ten = make_conv(f_ten, s_ten)

    # Fully Connected layers
    #f_ten = layers.AveragePooling2D()(f_ten)
    f_ten = layers.Flatten()(f_ten)

    f_ten = layers.Dense(den, use_bias=True)(f_ten)
    f_ten = layers.Activation('relu')(f_ten)

    f_ten = layers.Dense(den, use_bias=True)(f_ten)
    f_ten = layers.Activation('relu')(f_ten)

    f_ten = layers.Dense(out, use_bias=True)(f_ten)

    return f_ten

class VggNette(client_model.imagenette.ImagenetteBase):
  """VGG16 with BN for imagnette with just 10 output classes."""
  def suggested_optimizer(_self, batches_per_epoch):
    opt = keras.optimizers.Adam()
    print(f'Client optimizer: {opt.get_config()}', flush=True)
    return opt

  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    print('CNN {}'.format(type(self).__name__))
    den = 100
    out = 10

    # Convolutional layers
    f_ten, s_ten = make_conv(f_ten, s_ten)

    # Fully Connected layers
    f_ten = layers.Flatten()(f_ten)

    f_ten = layers.Dense(den, use_bias=False)(f_ten)
    f_ten = layers.BatchNormalization(name=f'Bn-dense')(f_ten)
    f_ten = layers.Activation('relu')(f_ten)
    f_ten = layers.Dropout(0.5)(f_ten)

    f_ten = layers.Dense(out, use_bias=True)(f_ten)

    return f_ten

  def load_pre(self):
    """Load pre-trained convolution weights, and random full."""
    self.load_weights(NETTE_WT)

  def set_conv_not_trainable(self):
    """Set lower conv layers not trainable."""
    for layer in self.layers[:-5]:
      layer.trainable = False
