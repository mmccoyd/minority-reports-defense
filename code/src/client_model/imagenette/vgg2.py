## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""VGG16-BN with more input flexibility. For Imagenette."""

import numpy as np
import tensorflow as tf
import tensorflow.keras as keras
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.callbacks import LearningRateScheduler

from client_model import SpaConv2D
from client_model.imagenette import conv_layers, INPUT_SHAPE
import lib.util.tensor as tensor # for LayerImgToStr, _d_print
from lib.util.tensor import debug_call, LayerImgToStr

_d_print = tensor._d_print

DEBUG = False
CONV_MODEL = '../../results/vgg16-bn-conv_model'
CONV_WT = '../../results/vgg16-bn-conv_wt/save.tf'


class VggNette2(models.Model):
  """[image, sparsity] -> logit."""

  """Arguments for a training ImageDataGenerator."""
  data_gen_args = dict(rotation_range=1,
                       zoom_range=0.1,
                       width_shift_range=0.1,
                       height_shift_range=0.1) # Good for Fashion and MNIST

  def suggested_optimizer(_self, batches_per_epoch):
    """Suggested optimizer is Adom w/ exp. decay 1e-3, 0.95, once per epoch."""
    return optimizers.Adam(
      learning_rate=optimizers.schedules.ExponentialDecay(
        1e-3, batches_per_epoch, 0.95))

  def __init__(self):
    """Get layers from child. Pass input/output to parent."""
    print('{}.{}'.format(type(self).__module__, type(self).__name__))
    den = 100
    out = 10

    # Inputs
    #place_image = layers.Input(shape=INPUT_SHAPE, name='Image',)
    #place_sparsity = layers.Input(shape=INPUT_SHAPE[:2] + (1,),
    #                              name='Sparsity',)

    if False: #DEBUG: # print first 10 rows of first image in each batch# BUGGY
      place_image = layers.Lambda(
        lambda p: tf.compat.v1.Print(
          p[0], [p[1]], 'CNN image rows ', first_n=300,
          summarize=10))([place_image, LayerImgToStr()(place_image)])

    # Conv layers
    conv_model = conv_layers.ConvLayers()
    conv_model.load_weights(CONV_WT)

    # Conv I/O
    f_in = conv_model.layers[0].input
    s_in = conv_model.layers[1].input
    f_out_conv = conv_model.layers[-1].output
    #print(f_in, s_in, f_out_conv)

    # Fully Connected layers
    f_ten = layers.Flatten()(f_out_conv)

    f_ten = layers.Dense(den, use_bias=False)(f_ten)
    f_ten = layers.BatchNormalization(name=f'Bn-dense')(f_ten)
    f_ten = layers.LeakyReLU()(f_ten)
    f_ten = layers.Dropout(0.5)(f_ten)

    f_ten = layers.Dense(out, use_bias=True)(f_ten)
    logits = f_ten

    # Model
    super().__init__(inputs=[f_in, s_in], outputs=logits)

  @debug_call(DEBUG)
  def call(self, inputs, *args, **kwargs):
    """Debug wrap of call so we can log its I/O shapes."""
    return super().call(inputs, *args, **kwargs)

  def load_pre(self):
    """Load pre-trained convolution weights, and random full."""
    pass #self.load_weights(CONV_WT)

  def mr_set_pretrained_as_trainable(self, trainable: bool = True):
    """Set lower conv layers not trainable."""
    for layer in self.layers[:-6]:
      layer.trainable = trainable
