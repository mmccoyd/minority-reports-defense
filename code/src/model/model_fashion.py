## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Fashion MNIST CNNs.

Fashion provides base class features. Children just create Layer chain.

Subclasses:
* Deotte: standard advanced features
* DeotteSparse: sparsity invarient CNs
* GTSRBLike: quick clone of GTSRB solution

Deotte from www.kaggle.com/cdeotte/how-to-choose-cnn-architecture-mnist
"""

import os

import tensorflow as tf
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten, Add
from tensorflow.keras.layers import Conv2D, MaxPooling2D, GlobalAveragePooling2D
from tensorflow.keras.layers import Lambda
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras import backend as K

from lib.layer.spaconv import SpaConv2D
import lib.util.tensor # for LayerImgToStr, _d_print
from model.model_base import OurModel

_d_print = lib.util.tensor._d_print
_d_print = lambda a, b: 0

INPUT_SHAPE = (28, 28, 1) #data.set_mnist.SHAPE
NUM_LABELS = 10 # data.set_mnist.NUM_LABELS,

DEBUG = False

class FashionBase(OurModel):
  """Base for fashion CNNs. Defines input_shape. Children define layer logic."""
  # pylint: disable=too-few-public-methods
  input_shape = INPUT_SHAPE  # For parent constructor

class Deotte(FashionBase):
  """Two double-convs, conv-pooling, batch norm, drop out. No sparsity."""
  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    cn1 = 32, (3, 3)
    pl1 = 32, (5, 5)
    cn2 = 64, (3, 3)
    pl2 = 64, (5, 5)
    den1 = 128
    drop = 0.4

    print('CNN {}: con:{} pl: {} con:{} pl:{} dense:{} drop:{:4.2f}'.format(
      type(self).__name__, cn1, pl1, cn2, pl2, den1, drop))

    # Conv 1.1 and 1.2
    for sub in [1, 2]:
      f_ten = Conv2D(cn1[0], cn1[1], use_bias=True, activation='relu')(f_ten)
      f_ten = BatchNormalization()(f_ten)

    # Pool 1
    f_ten = Conv2D(pl1[0], pl1[1], use_bias=True, activation='relu', strides=2,
                 padding='same')(f_ten)
    f_ten = BatchNormalization()(f_ten)
    f_ten = Dropout(drop)(f_ten)

    # Conv 2.1 and 2.2
    for sub in [1, 2]:
      f_ten = Conv2D(cn2[0], cn2[1], use_bias=True, activation='relu')(f_ten)
      f_ten = BatchNormalization()(f_ten)

    # Pool 2
    f_ten = Conv2D(pl2[0], pl2[1], use_bias=True, activation='relu', strides=2,
                 padding='same')(f_ten)
    f_ten = BatchNormalization()(f_ten)
    f_ten = Dropout(drop)(f_ten)

    # Flatten
    f_ten = Flatten()(f_ten)
    # Dense 1
    f_ten = Dense(den1, use_bias=True, activation='relu')(f_ten)
    f_ten = BatchNormalization()(f_ten)
    f_ten = Dropout(drop)(f_ten)
    # Dense 2
    lay_logit = Dense(NUM_LABELS, use_bias=True, name='logit')(f_ten)

    return lay_logit

class DeotteSparse(FashionBase):
  """Deotte + sparsity."""

  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""

    cn1 = 32, (3, 3)
    pl1 = 32, (5, 5)
    cn2 = 64, (3, 3)
    pl2 = 64, (5, 5)
    den1 = 128
    drop = 0.4

    print('CNN {}: con:{} pl: {} con:{} pl:{} dense:{} drop:{:4.2f}'.format(
      type(self).__name__, cn1, pl1, cn2, pl2, den1, drop))

    # Conv 1.1 and 1.2
    for sub in [1, 2]:
      lay = SpaConv2D(cn1[0], cn1[1], name='FS-Conv1.{}'.format(sub))
      f_ten, s_ten = lay([f_ten, s_ten])
      _d_print([f_ten, s_ten], 'FASHION out conv1.{}'.format(sub))
      f_ten = Activation('relu', name='F-Relu-1.{}'.format(sub))(f_ten)
      f_ten = BatchNormalization(name='F-Batnorm-1.{}'.format(sub))(f_ten)

    # Pool 1
    lay = SpaConv2D(pl1[0], pl1[1], name='F-Pool1-Conv',
                    padding='same', strides=2)
    f_ten, _s_ten = lay([f_ten, s_ten])
    _d_print([f_ten, _s_ten], 'FASHION first poll conv out')
    f_ten = Activation('relu', name='F-Pool1-Relu')(f_ten)
    f_ten = BatchNormalization(name='F-Pool1-Batnorm')(f_ten)

    f_ten = Dropout(drop, name='F-Drop1')(f_ten)
    s_ten = MaxPooling2D(pool_size=(2, 2), name='S-Pool1')(s_ten)
    _d_print(s_ten, 'FASHION first pool conv out REAL')

    # Conv 2.1 and 2.2
    for sub in [1, 2]:
      lay = SpaConv2D(cn2[0], cn2[1], name='FS-Conv2.{}'.format(sub))
      f_ten, s_ten = lay([f_ten, s_ten])
      _d_print([f_ten, s_ten], 'FASHION out conv2.{}'.format(sub))
      f_ten = Activation('relu', name='F-Relu-2.{}'.format(sub))(f_ten)
      f_ten = BatchNormalization(name='F-Batnorm-2.{}'.format(sub))(f_ten)

    # Pool 2
    lay = SpaConv2D(pl2[0], pl2[1], name='F-Pool2-Conv',
                    padding='same', strides=2)
    f_ten, _s_ten = lay([f_ten, s_ten])
    _d_print([f_ten, _s_ten], 'FASHION second poll conv out')
    f_ten = Activation('relu', name='F-Pool2-Relu')(f_ten)
    f_ten = BatchNormalization(name='F-Pool2-Batnorm')(f_ten)

    f_ten = Dropout(drop, name='F-Drop2')(f_ten)
    #s_ten = MaxPooling2D(pool_size=(2, 2))(s_ten)

    # Flatten
    f_ten = Flatten()(f_ten)
    # Dense 1
    f_ten = Dense(den1, use_bias=True, activation='relu')(f_ten)
    f_ten = BatchNormalization()(f_ten)
    f_ten = Dropout(drop)(f_ten)
    # Dense 2
    lay_logit = Dense(NUM_LABELS, use_bias=True, name='logit')(f_ten)

    return lay_logit


class GTSRBLike(FashionBase):
  """."""
  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    con1 = 120 #100
    con2 = 180 #150
    con3 = 280 #250
    den1 = 250 #200

    print('CNN {}: con {} con {} con {} dense {}'.format(
      cnn_name, con1, con2, con3, den1))

    # Conv 1 + pooling
    si_lay_1 = SparseInvConv2D(con1, (3, 3),
                               use_bias=False)([image, sparsity])
    _d_print(si_lay_1, 'GTSRB conv1 output')
    f_lay = BatchNormalization()(si_lay_1[0])
    f_lay = Activation('relu')(f_lay)

    f_lay = MaxPooling2D(pool_size=(2, 2))(f_lay)
    s_lay = MaxPooling2D(pool_size=(2, 2))(si_lay_1[1])
    _d_print(f_lay, 'GTSRB maxpool1 feature output')
    _d_print(s_lay, 'GTSRB maxpool1 sparsity output')


    # Conv 2 + pooling
    si_lay_2 = SparseInvConv2D(con2, (4, 4), use_bias=False)([f_lay, s_lay])
    _d_print(si_lay_2, 'GTSRB conv2 output')
    f_lay = BatchNormalization()(si_lay_2[0])
    f_lay = Activation('relu')(f_lay)

    f_lay = MaxPooling2D(pool_size=(2, 2))(f_lay)
    s_lay = MaxPooling2D(pool_size=(2, 2))(si_lay_2[1])
    _d_print(f_lay, 'GTSRB maxpool2 feature output')
    _d_print(s_lay, 'GTSRB maxpool2 sparsity output')


    # Conv 3 + pooling
    si_lay_3 = SparseInvConv2D(con3, (3, 3), use_bias=False)([f_lay, s_lay])
    _d_print(si_lay_3, 'GTSRB conv3 output')
    f_lay = BatchNormalization()(si_lay_3[0])
    f_lay = Activation('relu')(f_lay)

    f_lay = MaxPooling2D(pool_size=(2, 2))(f_lay)
    s_lay = MaxPooling2D(pool_size=(2, 2))(si_lay_3[1]) # Not use
    _d_print(f_lay, 'GTSRB maxpool3 feature output')


    # Flatten
    f_lay = Flatten()(f_lay)
    # Dense 1
    lay = Dense(den1, use_bias=False)(f_lay)
    lay = BatchNormalization()(lay)
    lay = Activation('relu')(lay)
    # Dense 2
    lay = Dense(NUM_LABELS, use_bias=True)(lay)
    lay_logit = Activation('relu')(lay)

    return lay_logit


class VGGSparse(FashionBase):
  """Deotte + sparsity."""

  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""

    cn1 = 64, (3, 3)
    pl1 = 64, (5, 5)
    cn2 = 128, (3, 3)
    pl2 = 128, (5, 5)
    cn3 = 256, (3, 3)
    pl3 = 256, (5, 5)
    cn4 = 512, (3, 3)
    pl4 = 512, (5, 5)
    den1 = 4096
    drop = 0.5

    print('CNN {}: con:{} con:{} con:{}, con:{}, dense:{} drop:{:4.2f}'.format(
      type(self).__name__, cn1, cn2, cn3, cn4, den1, drop))

    # Conv 1.1 and 1.2
    for sub in [1, 2]:
      f_ten, s_ten = SpaConv2D(cn1[0], cn1[1], padding="same", name='FS-Conv1.{}'.format(sub))([f_ten, s_ten])
      _d_print([f_ten, s_ten], 'FASHION out conv1.{}'.format(sub))
      f_ten = Activation('relu', name='F-Relu-1.{}'.format(sub))(f_ten)

    # Pool 1
    f_ten = MaxPooling2D(strides=(2,2), pool_size=(2, 2), name='F-Pool1')(f_ten)
    _d_print(s_ten, 'FASHION first pool conv out REAL')
    s_ten = MaxPooling2D(strides=(2,2), pool_size=(2, 2), name='S-Pool1')(s_ten)

    # Conv 2.1, 2.2
    for sub in [1, 2]:
      f_ten, s_ten = SpaConv2D(cn1[0], cn1[1], padding="same", name='FS-Conv2.{}'.format(sub))([f_ten, s_ten])
      _d_print([f_ten, s_ten], 'FASHION out conv2.{}'.format(sub))
      f_ten = Activation('relu', name='F-Relu-2.{}'.format(sub))(f_ten)
    
    # Pool 2
    f_ten = MaxPooling2D(strides=(2,2), pool_size=(2, 2), name='F-Pool2')(f_ten)
    s_ten = MaxPooling2D(strides=(2,2), pool_size=(2, 2), name='S-Pool2')(s_ten)
    
    # Conv 3.1, 3.2, 3.3
    for sub in [1, 2, 3]:
      f_ten, s_ten = SpaConv2D(cn1[0], cn1[1], padding="same", name='FS-Conv3.{}'.format(sub))([f_ten, s_ten])
      _d_print([f_ten, s_ten], 'FASHION out conv3.{}'.format(sub))
      f_ten = Activation('relu', name='F-Relu-3.{}'.format(sub))(f_ten)
    
    # Pool 3
    f_ten = MaxPooling2D(strides=(2,2), pool_size=(2, 2), name='F-Pool3')(f_ten)
    s_ten = MaxPooling2D(strides=(2,2), pool_size=(2, 2), name='S-Pool3')(s_ten)

    # Conv 4.1, 4.2, 4.3
    for sub in [1, 2, 3]:
      f_ten, s_ten = SpaConv2D(cn1[0], cn1[1], padding="same", name='FS-Conv4.{}'.format(sub))([f_ten, s_ten])
      _d_print([f_ten, s_ten], 'FASHION out conv4.{}'.format(sub))
      f_ten = Activation('relu', name='F-Relu-4.{}'.format(sub))(f_ten)
    
    # Pool 4
    f_ten = MaxPooling2D(strides=(2,2), pool_size=(2, 2), name='F-Pool4')(f_ten)
    # pretty sure we don't need to pool s_ten again since there's no more convolution after this
    # s_ten = MaxPooling2D(strides=(2,2), pool_size=(2, 2), name='S-Pool4')(s_ten)
    
    # Flatten
    f_ten = Flatten()(f_ten)
    # Dense 1, 2
    f_ten = Dense(den1, activation='relu', name="fc1")(f_ten)
    f_ten = Dense(den1, activation='relu', name="fc2")(f_ten)
    f_ten = Dropout(drop)(f_ten)
    # Dense 3 (final output, no softmax yet?)
    lay_logit = Dense(NUM_LABELS, use_bias=True, name='logit')(f_ten)

    return lay_logit

class ResNet(FashionBase):

  def _bn_relu(self, input):
    """Helper to build a BN -> relu block
    """
    norm = BatchNormalization(axis=3)(input)
    return Activation("relu")(norm)

  def _conv_bn_relu(self, **conv_params):
    """Helper to build a conv -> BN -> relu block
    """
    filters = conv_params["filters"]
    kernel_size = conv_params["kernel_size"]
    strides = conv_params.setdefault("strides", (1, 1))
    kernel_initializer = conv_params.setdefault("kernel_initializer", "he_normal")
    padding = conv_params.setdefault("padding", "same")
    kernel_regularizer = conv_params.setdefault("kernel_regularizer", l2(1.e-4))
    def f(input):
      conv = Conv2D(filters=filters, kernel_size=kernel_size,
                    strides=strides, padding=padding,
                    kernel_initializer=kernel_initializer,
                    kernel_regularizer=kernel_regularizer)(input)
      return self._bn_relu(conv)
    return f

  def _bn_relu_conv(self, **conv_params):
    """Helper to build a BN -> relu -> conv block.
    This is an improved scheme proposed in http://arxiv.org/pdf/1603.05027v2.pdf
    """
    filters = conv_params["filters"]
    kernel_size = conv_params["kernel_size"]
    strides = conv_params.setdefault("strides", (1, 1))
    kernel_initializer = conv_params.setdefault("kernel_initializer", "he_normal")
    padding = conv_params.setdefault("padding", "same")
    kernel_regularizer = conv_params.setdefault("kernel_regularizer", l2(1.e-4))

    def f(input):
        activation = self._bn_relu(input)
        return Conv2D(filters=filters, kernel_size=kernel_size,
                      strides=strides, padding=padding,
                      kernel_initializer=kernel_initializer,
                      kernel_regularizer=kernel_regularizer)(activation)

    return f

  def _shortcut(self, input, residual):
    """Adds a shortcut between input and residual block and merges them with "sum"
    """
    # Expand channels of shortcut to match residual.
    # Stride appropriately to match residual (width, height)
    # Should be int if network architecture is correctly configured.
    input_shape = K.int_shape(input)
    residual_shape = K.int_shape(residual)
    stride_width = int(round(input_shape[1] / residual_shape[1]))
    stride_height = int(round(input_shape[2] / residual_shape[2]))
    equal_channels = input_shape[3] == residual_shape[3]

    shortcut = input
    # 1 X 1 conv if shape is different. Else identity.
    if stride_width > 1 or stride_height > 1 or not equal_channels:
        shortcut = Conv2D(filters=residual_shape[3],
                          kernel_size=(1, 1),
                          strides=(stride_width, stride_height),
                          padding="valid",
                          kernel_initializer="he_normal",
                          kernel_regularizer=l2(0.0001))(input)

    return Add()([shortcut, residual])

  
  def _residual_block(self, block_function, filters, repetitions, is_first_layer=False):
    """Builds a residual block with repeating bottleneck blocks.
    """
    def f(input):
      for i in range(repetitions):
        init_strides = (1, 1)
        if i == 0 and not is_first_layer:
          init_strides = (2, 2)
        input = block_function(filters=filters, 
                               init_strides=init_strides,
                               is_first_block_of_first_layer=(is_first_layer and i == 0))(input)
      return input
    return f

  def basic_block(self, filters, init_strides=(1, 1), is_first_block_of_first_layer=False):
    """Basic 3 X 3 convolution blocks for use on resnets with layers <= 34.
    Follows improved proposed scheme in http://arxiv.org/pdf/1603.05027v2.pdf
    """
    def f(input):

        if is_first_block_of_first_layer:
            # don't repeat bn->relu since we just did bn->relu->maxpool
            conv1 = Conv2D(filters=filters, kernel_size=(3, 3),
                           strides=init_strides,
                           padding="same",
                           kernel_initializer="he_normal",
                           kernel_regularizer=l2(1e-4))(input)
        else:
            conv1 = self._bn_relu_conv(filters=filters, kernel_size=(3, 3),
                                  strides=init_strides)(input)

        residual = self._bn_relu_conv(filters=filters, kernel_size=(3, 3))(conv1)
        return self._shortcut(input, residual)

    return f

  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    
    # ResNet 18
    repetitions = [2, 2, 2, 2]

    # ResNet 34
    # repetitions = [3, 4, 6, 3]

    filters = 64
    f_ten = self._conv_bn_relu(filters=64, kernel_size=(7, 7), strides=(2, 2))(f_ten)
    f_ten = MaxPooling2D(pool_size=(3, 3), strides=(2, 2), padding="same")(f_ten)
    for i, r in enumerate(repetitions):
      f_ten = self._residual_block(self.basic_block, 
                                   filters=filters, 
                                   repetitions=r, 
                                   is_first_layer=(i == 0))(f_ten)
      filters *= 2
    f_ten = self._bn_relu(f_ten)
    f_ten = GlobalAveragePooling2D()(f_ten)
    f_ten = Flatten()(f_ten)
    lay_logit = Dense(NUM_LABELS, 
                      kernel_initializer="he_normal", 
                      activation="softmax",
                      name='logit')(f_ten)
    return lay_logit

class ResNetSparse(FashionBase):

  def _bn_relu(self, input):
    """Helper to build a BN -> relu block
    """
    norm = BatchNormalization(axis=3)(input)
    return Activation("relu")(norm)

  def _conv_bn_relu(self, **conv_params):
    """Helper to build a conv -> BN -> relu block
    """
    filters = conv_params["filters"]
    kernel_size = conv_params["kernel_size"]
    strides = conv_params.setdefault("strides", (1, 1))
    # kernel_initializer = conv_params.setdefault("kernel_initializer", "he_normal")
    padding = conv_params.setdefault("padding", "same")
    # kernel_regularizer = conv_params.setdefault("kernel_regularizer", l2(1.e-4))
    
    def f(input):
      f_ten, s_ten = SpaConv2D(filters=filters, 
                               kernel_size=kernel_size,
                               strides=strides, 
                               padding=padding,
                               name=conv_params["name"])(input)
      return self._bn_relu(f_ten), s_ten

    return f

  def _bn_relu_conv(self, **conv_params):
    """Helper to build a BN -> relu -> conv block.
    This is an improved scheme proposed in http://arxiv.org/pdf/1603.05027v2.pdf
    """
    filters = conv_params["filters"]
    kernel_size = conv_params["kernel_size"]
    strides = conv_params.setdefault("strides", (1, 1))
    # kernel_initializer = conv_params.setdefault("kernel_initializer", "he_normal")
    padding = conv_params.setdefault("padding", "same")
    # kernel_regularizer = conv_params.setdefault("kernel_regularizer", l2(1.e-4))

    def f(input):
        f_ten = self._bn_relu(input[0])
        s_ten = input[1]
        return SpaConv2D(filters=filters, 
                         kernel_size=kernel_size,
                         strides=strides, 
                         padding=padding,
                         name=conv_params["name"])([f_ten, s_ten])

    return f

  def _shortcut(self, input, residual, name):
    """Adds a shortcut between input and residual block and merges them with "sum"
    """
    # Expand channels of shortcut to match residual.
    # Stride appropriately to match residual (width, height)
    # Should be int if network architecture is correctly configured.
    input_shape = K.int_shape(input[0])
    residual_shape = K.int_shape(residual[0])
    stride_width = int(round(input_shape[1] / residual_shape[1]))
    stride_height = int(round(input_shape[2] / residual_shape[2]))
    equal_channels = input_shape[3] == residual_shape[3]

    shortcut = input
    # 1 X 1 conv if shape is different. Else identity.
    if stride_width > 1 or stride_height > 1 or not equal_channels:
        shortcut = SpaConv2D(filters=residual_shape[3],
                             kernel_size=(1, 1),
                             strides=(stride_width, stride_height),
                             padding="valid",
                             name=name)(input)

    return Add()([shortcut[0], residual[0]]), Add()([shortcut[1], residual[1]])

  
  def _residual_block(self, block_function, filters, repetitions, count, is_first_layer=False):
    """Builds a residual block with repeating bottleneck blocks.
    """
    def f(input):
      for i in range(repetitions):
        init_strides = (1, 1)
        if i == 0 and not is_first_layer:
          init_strides = (2, 2)
        input = block_function(filters=filters, 
                               name="{}_{}".format(count, i), 
                               init_strides=init_strides,
                               is_first_block_of_first_layer=(is_first_layer and i == 0))(input)
      return input
    return f

  def basic_block(self, filters, name, init_strides=(1, 1), is_first_block_of_first_layer=False):
    """Basic 3 X 3 convolution blocks for use on resnets with layers <= 34.
    Follows improved proposed scheme in http://arxiv.org/pdf/1603.05027v2.pdf
    """
    def f(input):

        if is_first_block_of_first_layer:
            # don't repeat bn->relu since we just did bn->relu->maxpool
            # conv1
            f_ten, s_ten = SpaConv2D(filters=filters, 
                                     kernel_size=(3, 3),
                                     strides=init_strides,
                                     padding="same",
                                     name="resconv_{}_0".format(name))(input)
        else:
            f_ten, s_ten = self._bn_relu_conv(filters=filters, 
                                              kernel_size=(3, 3),
                                              strides=init_strides,
                                              name="resconv_{}_0".format(name))(input)
        f_ten_res, s_ten_res = self._bn_relu_conv(filters=filters, 
                                                  kernel_size=(3, 3),
                                                  name="resconv_{}_1".format(name))([f_ten, s_ten])
        residual = [f_ten_res, s_ten_res]
        return self._shortcut(input, residual, name="shortcut_"+name)

    return f

  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    
    # ResNet 18
    repetitions = [2, 2, 2, 2]

    # ResNet 34
    # repetitions = [3, 4, 6, 3]

    filters = 64
    f_ten, s_ten = self._conv_bn_relu(filters=64, 
                                      kernel_size=(7, 7), 
                                      strides=(2, 2),
                                      name='conv_1')([f_ten, s_ten])
    
    f_ten = MaxPooling2D(pool_size=(3, 3), 
                         strides=(2, 2), 
                         padding="same")(f_ten)
    s_ten = MaxPooling2D(pool_size=(3, 3), 
                         strides=(2, 2), 
                         padding="same")(s_ten)

    for i, r in enumerate(repetitions):
      f_ten, s_ten = self._residual_block(self.basic_block, 
                                          filters=filters, 
                                          repetitions=r,
                                          count=i, 
                                          is_first_layer=(i == 0))([f_ten, s_ten])
      filters *= 2

    f_ten = self._bn_relu(f_ten)
    f_ten = GlobalAveragePooling2D()(f_ten)
    f_ten = Flatten()(f_ten)
    lay_logit = Dense(NUM_LABELS, 
                      kernel_initializer="he_normal", 
                      activation="softmax",
                      name='logit')(f_ten)
    return lay_logit