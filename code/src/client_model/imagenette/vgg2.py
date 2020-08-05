## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""VGG16-BN with more input flexibility. For Imagenette."""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import imagenet_utils
from tensorflow.keras.callbacks import LearningRateScheduler
from tensorflow.keras.layers.experimental import preprocessing

import tensorflow_addons as tfa

from client_model import SpaConv2D
from client_model.imagenette import conv_layers
import lib.util.tensor as tensor # for LayerImgToStr, _d_print
from lib.util.tensor import debug_call, LayerImgToStr

_d_print = tensor._d_print

DEBUG = False
CONV_MODEL = '../../results/vgg16-bn-conv_model'
CONV_WT = '../../results/vgg16-bn-conv_wt/save.tf'

BOUNDS_EP = [1 * ep for ep in [20, 40, 60, 80, 100, 120, 140]]

CY_EP_PER_STEP = 2.5  # Epochs per step. Cycle is twice this
CY_EP_PER_CY = 2 * CY_EP_PER_STEP  # The definition of Cycle = 2 * Steps. Fixed
CY_BOUNDS_CY = [ep / CY_EP_PER_CY for ep in BOUNDS_EP]# bounds cycles. Fixed

LR_VALUES = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]

@tf.function
def expected_data_preprocess(image: np.ndarray, label):
  """Process image: /255. -> [0, 1]."""
  image = tf.cast(image, tf.float32)
  image = image / 255.
  return image, label

@tf.function
def expected_preprocess(image: np.ndarray, label):
  """Process image: From [0 255] RGB -> BGR -> 0-center by channel for ImageNet
  """
  return imagenet_utils.preprocess_input(image, mode='caffe'), label

def expected_augment(rows, cols):
  def expected_data_augment(image: tf.Tensor):
    """Flip Rotate(-0.02, 0.02) Zoom(-0.1, 0.1) Crop"""
    image = preprocessing.RandomFlip(mode='horizontal')(image, training=True)
    image = preprocessing.RandomRotation((-0.02, 0.02))(image, training=True)
    image = preprocessing.RandomZoom((-0.1, 0.1))(image, training=True)
    image = preprocessing.RandomCrop(rows, cols)(image, training=True)
    return image
  return expected_data_augment

class VggNette2(models.Model):
  """[image, sparsity] -> logit."""

  def mr_expected_data_preprocess(_self):
    return expected_preprocess

  def mr_expected_data_augment(self):
    model_shape = self.layers[0].input_shape[0][1:]#[row, col, chan]
    rows, cols, _ = model_shape
    return expected_augment(rows, cols)

  """Arguments for a training ImageDataGenerator."""
  data_gen_args = dict(rotation_range=1,
                       zoom_range=0.1,
                       width_shift_range=0.1,
                       height_shift_range=0.1) # Good for Fashion and MNIST

  def mr_suggested_optimizer(_self, batches_per_epoch):
    """Suggested optimizer is Adom w/ exp. decay 1e-3, 0.95, once per epoch."""

    args_piecewisdecay = dict(boundaries=CY_BOUNDS_CY, values=LR_VALUES)
    opt = optimizers.Adam(
      learning_rate=tfa.optimizers.CyclicalLearningRate(
        initial_learning_rate=1e-6,
        maximal_learning_rate=1e-1,
        step_size=batches_per_epoch * CY_EP_PER_STEP,
        scale_fn=optimizers.schedules.PiecewiseConstantDecay(
          **args_piecewisdecay)
      )
    )

    #opt = tfa.optimizers.RectifiedAdam()

    # Lookahead
    #opt = tfa.optimizers.Lookahead(opt, sync_period=3, slow_step_size=0.8)

    print(f'Scale fn boundaries/values: {args_piecewisdecay}')

    print(f'Client optimizer: {opt.get_config()}', flush=True)
    return opt


  ############
  def __init__(self, input_size: int):
    """Get layers from child. Pass input/output to parent."""
    print(f'{type(self).__module__}.{type(self).__name__}: input:{input_size}')
    den = 150
    out = 10

    # Image shape
    input_shape = (input_size, input_size, 3)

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
    conv_model = conv_layers.ConvLayers(input_shape)
    #conv_model.load_weights(CONV_WT)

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

    # Save members (once have Functional parent)
    self.mr_input_shape = input_shape

  @debug_call(DEBUG)
  def call(self, inputs, *args, **kwargs):
    """Debug wrap of call so we can log its I/O shapes."""
    return super().call(inputs, *args, **kwargs)

  def mr_set_convs_trainable(self, _level: int = 0):
    """Does nothing."""
    pass

  #def mr_set_pretrained_as_trainable(self, trainable: bool = True):
  #  """Set lower conv layers not trainable."""
  #  for layer in self.layers[:-6]:
  #    layer.trainable = trainable

  def get_config(self):
    config = {'input_size': self.mr_input_shape[0]}
    base_config = super().get_config()
    return dict(list(base_config.items()) + list(config.items()))
