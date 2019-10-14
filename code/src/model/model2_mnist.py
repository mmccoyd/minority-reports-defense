## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Make mnist (logit) model, without subclassing model."""
from typing import Tuple
from functools import reduce

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.models import Model

# To build SpaConv
import tensorflow.keras.backend as K
from tensorflow.keras.layers import Multiply, Add, Lambda
from tensorflow.python.keras import initializers

from data.util import img_to_str
#from layer.spa_conv_v5 import SpaConv2D
from lib.layer.spaconv import SpaConv2D
from lib.layer.add_patch import AddPatch

_d_print = lambda a, b: 0

INPUT_SHAPE = (28, 28, 1)
NUM_LABELS = 10

EPSILON = 1e-7

DEBUG = False

def make_model(model_name,
               *,
               softmax: bool = False,
               expects_sparse = True,
               base_image=None,
               input_shape = INPUT_SHAPE,
               shift=(0, 0)):
  """
  Make model with inputs: [image, sparsity], [image], or [sticker].

  Can:
  - Create fake sparsity layer to feed to core layers, or also
  - Patch input sticker into larger base image.

  Args:
  - model_name: String key in _FUNC_DICT below.
  - softmax: Add a softmax after logit layer.
  - expects_sparse: Input to model is [image, sparsity].
      If False, adds a fake all-present sparsity input internally.

  - base_image: An image that has the input added to as a sticker attack.
    Allows generating such a sticker attack for some location.
    * If given:
       - Model holds base image, adds input to it before feeding to layer chain
       - Need to set input_shape appropriately.
       - Forces expects_sparse to be False.
  - input_shape: Shape of image or sticker. (rows, cols, channels)
  - shift: How much to shift sticker from top left. (row, col).

  Layers that store weights need to have names.
  Otherwise the fake sparse and patching cause miss loads.

  Calls a core layer's constructor method from _FUNC_DICT, based on model_name.
  """
  assert base_image is None  # for now, as seem not need here

  # Arg clean up
  base = base_image.copy() if base_image is not None else None
  del base_image
  if base is not None:
    expects_sparse = False
  row, col = shift

  # Image input
  ten_image = Input(shape=input_shape, dtype=tf.float32, name='input_image')
  model_inputs = [ten_image]

  # Add to base image, optional
  if base is not None:  # Zero part of base, attach input image
    base[row:row + input_shape[0], col:col + input_shape[1], :] = 0.0
    if DEBUG: print(img_to_str(base, is_255=True))
    ten_image = AddPatch(base.shape, base, shift, name='add_patch')(
      ten_image)

  # Add fake sparsity, optional
  if expects_sparse:
    ten_sparsity = Input(shape=input_shape, name='sparsity',)
    model_inputs.append(ten_sparsity)
  else:
    shape = input_shape if base is None else base.shape[:-1] + (1,)
    ten_sparsity = tf.constant(1, shape=(1,) + shape, name='fake_sparsity',
                               dtype=tf.float32)

  # Layer chain on: [image, sparsity]
  f_ten = _FUNC_DICT[model_name](ten_image, ten_sparsity)

  # Softmax, optional
  if softmax:
    f_ten = Activation('softmax', name='softmax')(f_ten)

  # Model
  model_ = Model(inputs=model_inputs, outputs=f_ten,
                 name=_FUNC_DICT[model_name].__name__)
  #model_.summary()
  return model_


def spaconv(filters: int, kern_size: Tuple, ident: int,
            f_ten: tf.Tensor, s_ten: tf.Tensor):
  """Build sparsity invarient convolution as collection of layers."""
  # Expected points of data in convolution
  #expected = reduce(lambda x, y: x*y, kern_size)

  # Conv: features
  f_ten = Multiply(name=f'{ident}-SP-ensure')([f_ten, s_ten])  # fails w/ s_ten
  outputs = Conv2D(filters, kern_size, use_bias=False,
                   name=f'{ident}-SP-CV-f')(f_ten)

  # Conv: sparsity counts
  counts = Conv2D(1, kern_size,
                  use_bias=True,
                  kernel_initializer=initializers.Ones(),
                  bias_initializer=initializers.Constant(EPSILON),
                  trainable=False,
                  name=f'{ident}-SP-CV-s')(s_ten)

  # Normalize by number of features present
  #outputs = Lambda(lambda f_c: tf.divide(f_c[0], f_c[1]))([outputs, counts])
  # Scale back up to as if all features present (a change from paper)
  # outputs =

  sparse_out = MaxPooling2D(pool_size=kern_size, name=f'{ident}-SP-pool')(s_ten)

  return outputs, sparse_out

def mnist_SpaBatchNorm(f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
  """Keras MNIST CNN. Augmented toward using sparsity. For testing."""

  con1 = 32
  con2 = 64
  den1 = 128
  print(f'CNN : conv{con1}-BN  conv{con2}-BN MaxPool dense{den1}-BN')

  ten, _sparse = spaconv(con1, (3, 3), ident=0, f_ten=f_ten, s_ten=s_ten)

  ### Rest of model
  ten = BatchNormalization(name='1-BN')(ten)
  ten = Activation('relu', name='1-relu')(ten)

  ten = Conv2D(con2, (3, 3), use_bias=False, name='2-CV')(ten)
  ten = BatchNormalization(name='2-BN')(ten)
  ten = Activation('relu', name='2-relu')(ten)

  ten = MaxPooling2D(pool_size=(2, 2))(ten)
  ten = Flatten()(ten)

  ten = Dense(den1, use_bias=False, name='Dense-1')(ten)
  ten = BatchNormalization(axis=1, name='Dense-BN')(ten)
  ten = Activation('relu', name='Dense-relu')(ten)

  ten = Dense(NUM_LABELS, name='logit')(ten)

  return ten


def mnist_BatchNorm(f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
  """Keras MNIST CNN w/ BatchNormal. Ignores sparsity input"""
  del s_ten

  con1 = 32
  con2 = 64
  den1 = 128
  print(f'CNN : conv{con1}-BN  conv{con2}-BN MaxPool dense{den1}-BN')

  ten = Conv2D(con1, (3, 3), use_bias=False, name='1-CV')(f_ten)
  ten = BatchNormalization(name='1-BN')(ten)
  ten = Activation('relu', name='1-relu')(ten)

  ten = Conv2D(con2, (3, 3), use_bias=False, name='2-CV')(ten)
  ten = BatchNormalization(name='2-BN')(ten)
  ten = Activation('relu', name='2-relu')(ten)

  ten = MaxPooling2D(pool_size=(2, 2))(ten)
  ten = Flatten()(ten)

  ten = Dense(den1, use_bias=False, name='Dense-1')(ten)
  ten = BatchNormalization(axis=1, name='Dense-BN')(ten)
  ten = Activation('relu', name='Dense-relu')(ten)

  ten = Dense(NUM_LABELS, name='logit')(ten)

  return ten

def mnist_DeotteConvPoolSparse(f_ten: tf.Tensor, s_ten: tf.Tensor
                               ) -> tf.Tensor:
  """Deotte with conv pool and sparsity for each convolution

  https://www.kaggle.com/cdeotte/how-to-choose-cnn-architecture-mnist
  """
  cn1 = 32, (3, 3)
  pl1 = 32, (2, 2)
  cn2 = 64, (3, 3)
  pl2 = 64, (2, 2)
  den1 = 128
  drop = 0.4
  print(f'CNN : conv{cn1}-pl{pl1} conv{cn2}-pl{pl2} '
        f'dense{den1} drop{drop:4.2f}')

  if DEBUG: # print first 10 rows of first image in each batch
    f_ten = Lambda(
      lambda p: tf.Print(
        p[0], [p[1]], 'CNN image rows ', first_n=300,
        summarize=10))([image, util.tensor.LayerImgToStr()(f_ten)])

  # Conv 1.1 and 1.2
  for sub in [1, 2]:
    f_ten, s_ten = SpaConv2D(cn1[0], cn1[1], name=f'FS-1.{sub}-Conv')(
      [f_ten, s_ten])
    _d_print([f_ten, s_ten], f'FS-1.{sub}-Conv Out')
    f_ten = Activation('relu', name=f'F-1.{sub}-Relu')(f_ten)
    f_ten = BatchNormalization(name=f'F-1.{sub}-Batnorm')(f_ten)

  # Pool 1
  f_ten, _s_ten = SpaConv2D(pl1[0], pl1[1], name='F-Pool-1-Conv',
                            padding='same', strides=2)([f_ten, s_ten])
  _d_print([f_ten, _s_ten], 'F-Poll-1-Conv out')
  f_ten = Activation('relu', name='F-Pool-1-Relu')(f_ten)
  f_ten = BatchNormalization(name='F-Pool-1-Batnorm')(f_ten)

  s_ten = MaxPooling2D(pool_size=(2, 2), name='S-Pool-1')(s_ten)
  _d_print(s_ten, 'Pool conv 1 out REAL')

  f_ten = Dropout(drop, name='F-Drop-1')(f_ten)


  # Conv 2.1 and 2.2
  for sub in [1, 2]:
    f_ten, s_ten = SpaConv2D(cn2[0], cn2[1], name=f'FS-2.{sub}-Conv')(
      [f_ten, s_ten])
    _d_print([f_ten, s_ten], f'Out conv2.{sub}')
    f_ten = Activation('relu', name=f'F-2.{sub}-Relu')(f_ten)
    f_ten = BatchNormalization(name=f'F-2.{sub}-Batnorm')(f_ten)

  # Pool 2
  f_ten, _s_ten = SpaConv2D(pl2[0], pl2[1], name='F-Pool-2-Conv',
                            padding='same', strides=2)([f_ten, s_ten])
  _d_print([f_ten, _s_ten], 'F-Poll-2 conv out')
  f_ten = Activation('relu', name='F-Pool-2-Relu')(f_ten)
  f_ten = BatchNormalization(name='F-Pool-2-Batnorm')(f_ten)

  f_ten = Dropout(drop, name='F-Drop-2')(f_ten)


  # Flatten
  f_ten = Flatten()(f_ten)
  # Dense 1
  f_ten = Dense(den1, use_bias=True, name='Dense-1', activation='relu')(f_ten)
  f_ten = BatchNormalization(name='Dense-1-BN')(f_ten)
  f_ten = Dropout(drop, name='Dense-1-Drop')(f_ten)
  # Dense 2
  logit_tensor = Dense(NUM_LABELS, use_bias=True, name='logit')(f_ten)

  return logit_tensor


_FUNC_DICT = {
  'mnist' : mnist_DeotteConvPoolSparse,
  'mnist_BatchNorm' : mnist_BatchNorm,
  'mnist_SpaBatchNorm' : mnist_SpaBatchNorm,
  'mnist_DeotteConvPoolSparse' : mnist_DeotteConvPoolSparse,
}
