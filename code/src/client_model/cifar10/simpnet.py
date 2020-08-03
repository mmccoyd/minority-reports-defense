## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
SimpNet600 from 'Towards Principled ...: Introducing SimpNet'. Dense|Sparse.
"""

import numpy as np
import tensorflow as tf
import tensorflow.keras as keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import LearningRateScheduler
import tensorflow_addons as tfa

from client_model import SpaConv2D
import client_model.cifar10 as cifar10
import lib.util.tensor as tensor # for LayerImgToStr, _d_print

_d_print = tensor._d_print

BOUNDS_EP = [20, 40, 60, 80, 100]   # Epochs of LR decay boundaries
BOUNDS_EP = [5 * ep for ep in [20, 40, 60, 80, 100, 120, 140]]

# Cyclic LR: Cycle is step up + step down.
CY_EP_PER_STEP = 2.5  # Epochs per step. Cycle is twice this
CY_EP_PER_CY = 2 * CY_EP_PER_STEP  # The definition of Cycle = 2 * Steps. Fixed
CY_BOUNDS_CY = [ep / CY_EP_PER_CY for ep in BOUNDS_EP]# bounds cycles. Fixed

LR_VALUES = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]

DEBUG = True

def expected_data_preprocess(image: np.ndarray, label):
  """[0 255] RGB to [0 1]. Though CIFAR is not training well for some reason"""
  image = tf.cast(image, tf.float32) / 255.0
  return image, label

class SimpNet600Dense(cifar10.Cifar10Base):
  """Simple network using BN etc. Just 600k parameters.

  From "Towards Principled Design of Deep Convolutional Networks:
         Introducing SimpNet" (https://arxiv.org/abs/1802.06205).

  Their Paper/code details:
  - AdaDelta
    - LR scheduler:
      - base_ln: 0.1
      - LR: 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6,  1e-7
      - step : 50k,   95k,  153k, 195k, 220k, 270k
  - regularizer: wt decay L2 0.005
  - max iter: 400k
  - Xavier initializer
  -
  """
  filters = {1: 40, 2: 60, 5: 72, 6: 73, 10: 81, 11: 82, 12: 90, 13: 120,}
  kern = 3
  drop = 0.1
  conv_args = dict(kernel_initializer=keras.initializers.he_normal(),
                   kernel_regularizer=keras.regularizers.l2(0.003),
  )
  def mr_expected_data_preprocess(_self):
    return expected_data_preprocess

  def mr_suggested_optimizer(_self, batches_per_epoch):

    # AdamW: runs CPU but not GPU
    step = tf.Variable(0, trainable=False)
    schedule = tf.optimizers.schedules.PiecewiseConstantDecay(
      [10000, 15000], [1e-0, 1e-1, 1e-2])
    # lr and wd can be a function or a tensor
    lr = 1e-1 * schedule(step)
    wd = lambda: 1e-4 * schedule(step)
    not_opt = tfa.optimizers.AdamW(learning_rate=lr, weight_decay=wd)


    their_opt = keras.optimizers.Adadelta(  # trying to match theirs
      learning_rate=keras.optimizers.schedules.PiecewiseConstantDecay(
        BOUNDS_EP, LR_VALUES)
    )
    old_opt = keras.optimizers.Adam(
      learning_rate=tfa.optimizers.Triangular2CyclicalLearningRate(
        initial_learning_rate=1e-4,
        maximal_learning_rate=1e-2,
        step_size=batches_per_epoch * CY_EP_PER_STEP,
        scale_mode="cycle",
        name="MyCyclicScheduler")
    )
    opt = tfa.optimizers.Lookahead(keras.optimizers.SGD(0.002)) # runs
    opt = tfa.optimizers.Lookahead(their_opt) # fails

    args_piecewisdecay = dict(boundaries=CY_BOUNDS_CY, values=LR_VALUES)
    opt = keras.optimizers.Adam(
      learning_rate=tfa.optimizers.CyclicalLearningRate(
        initial_learning_rate=1e-6,
        maximal_learning_rate=1e-1,
        step_size=batches_per_epoch * CY_EP_PER_STEP,
        scale_fn=keras.optimizers.schedules.PiecewiseConstantDecay(
          **args_piecewisdecay)
      )
    )
    print(f'Scale fn boundaries/values: {args_piecewisdecay}')

    print(f'Client optimizer: {opt.get_config()}', flush=True)
    return opt

  def _group(self, idx, wt_num, inputs, drop=None):
    """Make layer group. Input is f_ten."""
    drop = self.drop if drop is None else drop
    f_ten = layers.Conv2D(self.filters[wt_num], self.kern, padding='same',
                          name=f'Conv{idx}',
                          **self.conv_args)(inputs)
    _d_print(f_ten, f'Conv{idx} out')
    f_ten = layers.Activation('relu', name=f'Relu{idx}')(f_ten)
    f_ten = layers.BatchNormalization(name=f'BN{idx}')(f_ten)
    if drop != 0:
      f_ten = layers.Dropout(drop, name=f'Drop{idx}')(f_ten)

    _d_print(f_ten, f'Conv{idx} out final')

    return f_ten

  def _pool(self, idx, inputs, drop):
    """Make max pooling layer(s). Input is f_ten"""
    f_ten = inputs
    f_ten = layers.MaxPooling2D(pool_size=(2, 2), name=f'Pool{idx}')(f_ten)
    f_ten = layers.Dropout(drop, name=f'Drop{idx}')(f_ten)
    _d_print(f_ten, f'Pool{idx} out')
    return f_ten

  def _make_layers(self, ten):
    """Make layers from tensor input, which could be f_ten or [f_ten, s_ten]."""
    ten = self._group(1, 1, ten)

    ten = self._group(2, 2, ten)
    ten = self._group(3, 2, ten)
    ten = self._group(4, 2, ten)

    ten = self._group(5, 5, ten, drop=0)

    ten = self._pool(5, ten, drop=0.1)

    ten = self._group(6, 6, ten)
    ten = self._group(7, 6, ten)
    ten = self._group(8, 6, ten)
    ten = self._group(9, 6, ten)

    ten = self._group(10, 10, ten, drop=0)

    ten = self._pool(10, ten, drop=0.2)

    ten = self._group(11, 11, ten, drop=0.2)

    ten = self._group(12, 12, ten, drop=0.2)

    ten = self._group(13, 13, ten, drop=0)
    return ten

  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    del s_ten

    print(f'CNN {type(self).__name__}: Args: {self.conv_args}')

    # Make early layers
    ten = self._make_layers(f_ten)

    # Make final layers
    ten = layers.GlobalMaxPooling2D(name='MaxPool')(ten)
    ten = layers.Dropout(0.2, name='Drop_last')(ten)
    _d_print(ten, 'Drop')

    ten = layers.Dense(cifar10.NUM_LABELS)(ten)
    _d_print(ten, 'Dense')

    return ten  # logit

class SimpNet600Sparse(SimpNet600Dense):
  """Sparse version."""

  def _group(self, idx, wt_num, inputs, drop=None):
    """Make layer group. Input is [f_ten, s_ten]."""
    # Clean up inputs
    drop = self.drop if drop is None else drop
    f_ten, s_ten = inputs

    # Conv, Relu, BN, Drop
    f_ten, s_ten = SpaConv2D(
      self.filters[wt_num], self.kern, padding='same', use_bias=False,
      name=f'Conv{idx}', **self.conv_args)([f_ten, s_ten])
    _d_print([f_ten, s_ten], f'Conv{idx} out')
    f_ten = layers.Activation('relu', name=f'Relu{idx}')(f_ten)
    f_ten = layers.BatchNormalization(name=f'BN{idx}')(f_ten)
    if drop != 0:
      f_ten = layers.Dropout(drop, name=f'Drop{idx}')(f_ten)

    _d_print([f_ten, s_ten], f'Conv{idx} out final')
    return f_ten, s_ten

  def _pool(self, idx, inputs, drop):
    """Make max pooling layers. Input is [f_ten, s_ten]."""
    # Separate inputs
    f_ten, s_ten = inputs

    # Max pool both. Drop for f_ten
    f_ten = layers.MaxPooling2D(pool_size=(2, 2), name=f'Pool{idx}')(f_ten)
    f_ten = layers.Dropout(drop, name=f'Drop{idx}')(f_ten)
    s_ten = layers.MaxPooling2D(pool_size=(2, 2), name=f'Pool{idx}-Sp')(s_ten)

    _d_print([f_ten, s_ten], f'Pool{idx} out')
    return f_ten, s_ten

  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    print(f'CNN {type(self).__name__}: Args: {self.conv_args}')

    # Make sparse layers
    f_ten, s_ten = self._make_layers([f_ten, s_ten])

    # Make final layers
    f_ten = layers.GlobalMaxPooling2D(name='MaxPool')(f_ten)
    f_ten = layers.Dropout(0.2, name='Drop_last')(f_ten)
    _d_print(f_ten, 'Drop')

    f_ten = layers.Dense(cifar10.NUM_LABELS)(f_ten)
    _d_print(f_ten, 'Dense')

    return f_ten  # logit
