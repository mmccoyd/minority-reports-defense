## Copyright (C) 2017, 2018, 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
(E)MNIST CNNs.

Subclasses:
* LeNet: LeNet-5 type tensorflow example one.
* BatchNorm: keras example but with dropout changed to BatchNormalization.
* Ciresan: multi column deep
* DeotteSimple
* DeotteConvPool
* DeotteConvPoolSparse
"""
import os

import tensorflow as tf
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Lambda
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.models import Model


from layer.spa_conv_v5 import SpaConv2D
import model.model_base  # for OurModel
import util.tensor  # for LayerImgToStr, _d_print

_d_print = util.tensor._d_print
_d_print = lambda a, b: 0

INPUT_SHAPE = (28, 28, 1) #data.set_mnist.SHAPE
NUM_LABELS = 10 # data.set_mnist.NUM_LABELS,

DEBUG = False

class MnistBase(model.model_base.OurModel):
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
        conf_file.write(
            f'{INPUT_SHAPE} {NUM_LABELS} {type(self).__name__}')

    # Helper properties
    self.image_shape = INPUT_SHAPE
    self.num_labels = NUM_LABELS

    # Inputs
    place_image = Input(shape=INPUT_SHAPE, name='image',)
    place_sparsity = Input(shape=INPUT_SHAPE, name='sparsity',)
    print('\nModel: Input', place_image, place_sparsity)

    # Inner layers
    logit_ten = self._create(place_image, place_sparsity)
    print('Model: create makes ', type(logit_ten), logit_ten)

    # Model Inner
    inner_model = Model(inputs=[place_image, place_sparsity], outputs=logit_ten)
    print('Model: inner model ', type(inner_model))

    # Helper properties for CW attack
    #inner_model.image_shape = INPUT_SHAPE
    #inner_model.image_size = INPUT_SHAPE[0]
    #inner_model.num_channels = INPUT_SHAPE[-1]
    #inner_model.num_labels = NUM_LABELS

    #print('\n\n inner_model')
    #inner_model.summary(line_length=120, positions=[.33, .66, .75, 1.])

    # Model Outer
    logit_ten_2 = inner_model([place_image, place_sparsity])
    soft_max = Activation('softmax', name='softmax')(logit_ten_2)
    super().__init__(inputs=[place_image, place_sparsity], outputs=soft_max)

    # Some handy names
    self.inner_model = inner_model
    self.place_image = place_image
    self.place_sparsity = place_sparsity
    self.logit_ten = logit_ten


class LeNet(MnistBase):
  """Tensorflow tutorial MNIST CNN aka LeNet-5.

  LeNet5 was:
    conv 5x5 -> max pool 2x2 -> 6 maps of 14x14
    conv 5b5 -> max pool 2x2 -> 16 maps of 5x5
  """
  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    # initially used keras.optimizers.Adam(lr=1e-4) with this
    con1 = 32
    con2 = 64
    den1 = 128
    drop = 0.5
    print('CNN {}: con:{} con:{} dense:{} drop:{:4.2f}'.format(
      type(self).__name__, con1, con2, den1, drop))

    if DEBUG: # print first 10 rows of first image in each batch
      f_ten = Lambda(
        lambda p: tf.Print(
          p[0], [p[1]], 'CNN image rows ', first_n=300,
          summarize=10))([image, util.tensor.LayerImgToStr()(f_ten)])

    # Conv 1 + pooling
    f_ten, s_ten = SpaConv2D(con1, (5, 5), use_bias=True)([f_ten, s_ten])
    _d_print([f_ten, s_ten], 'MNIST first conv output')
    f_ten = BatchNormalization()(f_ten)
    f_ten = Activation('relu')(f_ten)

    f_ten = MaxPooling2D(pool_size=(2, 2))(f_ten)
    s_ten = MaxPooling2D(pool_size=(2, 2))(s_ten)
    _d_print([f_ten, s_ten], 'MNIST maxpool output')

    # Conv 2 + pooling
    f_ten, s_ten = SpaConv2D(con2, (5, 5), use_bias=True)([f_ten, s_ten])
    _d_print([f_ten, s_ten], 'MNIST second conv output')
    f_ten = BatchNormalization()(f_ten)
    f_ten = Activation('relu')(f_ten)

    f_ten = MaxPooling2D(pool_size=(2, 2))(f_ten)
    s_ten = MaxPooling2D(pool_size=(2, 2))(s_ten) # not use

    # Flatten
    f_ten = Flatten()(f_ten)

    f_ten = Dense(den1, use_bias=True)(f_ten)
    f_ten = Activation('relu')(f_ten)

    f_ten = Dropout(drop)(f_ten)
    f_ten = Dense(NUM_LABELS, use_bias=True, name='logit')(f_ten)

    return f_ten

class BatchNorm(MnistBase):
  """Keras MNIST CNN + BatchNormal   not 2x Dropout"""
  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    # For EMNIST
    # initially used keras.optimizers.Adadelta() with this
    con1 = 32
    con2 = 64
    den1 = 128
    print('CNN {}: con:{} BN con:{} BN dense:{} BN BN'.format(
      type(self).__name__, con1, con2, den1))

    ten = Conv2D(con1, (3, 3), use_bias=False)(f_ten)
    ten = BatchNormalization()(ten)
    ten = Activation('relu', name='relu-1')(ten)

    ten = Conv2D(con2, (3, 3), use_bias=False)(ten)
    ten = BatchNormalization()(ten)
    ten = Activation('relu', name='relu-2')(ten)

    ten = MaxPooling2D(pool_size=(2, 2))(ten)
    ten = Flatten()(ten)

    ten = Dense(den1, use_bias=False)(ten)
    ten = BatchNormalization(axis=1)(ten)
    ten = Activation('relu', name='relu-3')(ten)

    ten = Dense(NUM_LABELS, use_bias=False)(ten)
    ten = BatchNormalization(axis=1, name='logit')(ten)

    return ten


class Ciresan(MnistBase):
  """Ciresan': # 2012 Multi-column deep neural networks for im."""
  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    # initially used keras.optimizers.Adam(lr=1e-4) with this
    cn1 = 20, (4, 4)
    pl1 = (2, 2)
    cn2 = 40, (5, 5)
    pl2 = (3, 3)
    den1 = 150
    drop = 0.3
    print('CNN {}: con:{} pl: {} con:{} pl:{} dense:{} drop:{:4.2f}'.format(
      type(self).__name__, cn1, pl1, cn2, pl2, den1, drop))

    if DEBUG: # print first 10 rows of first image in each batch
      f_ten = Lambda(
        lambda p: tf.Print(
          p[0], [p[1]], 'CNN image rows ', first_n=300,
          summarize=10))([image, util.tensor.LayerImgToStr()(f_ten)])

    # Conv 1 + pooling
    f_ten, s_ten = SpaConv2D(cn1[0], cn1[1], use_bias=True)(
      [f_ten, s_ten])
    _d_print([f_ten, s_ten], 'MNIST first conv output')
    f_ten = BatchNormalization()(f_ten)
    f_ten = Activation('relu')(f_ten)

    f_ten = MaxPooling2D(pool_size=pl1)(f_ten)
    s_ten = MaxPooling2D(pool_size=pl1)(s_ten)
    _d_print([f_ten, s_ten], 'MNIST maxpool output')


    # Conv 2 + pooling
    f_ten, s_ten = SpaConv2D(cn2[0], cn2[1], use_bias=True)(
      [f_ten, s_ten])
    _d_print([f_ten, s_ten], 'MNIST second conv output')
    f_ten = BatchNormalization()(f_ten)
    f_ten = Activation('relu')(f_ten)

    f_ten = MaxPooling2D(pool_size=pl2)(f_ten)
    s_ten = MaxPooling2D(pool_size=pl2)(s_ten)

    # Flatten
    f_ten = Flatten()(f_ten)

    f_ten = Dense(den1, use_bias=True)(f_ten)
    f_ten = Activation('relu')(f_ten)

    f_ten = Dropout(drop)(f_ten)

    f_ten = Dense(NUM_LABELS, use_bias=True, name='logit')(f_ten)

    return f_ten


class DeotteSimple(MnistBase):
  """Deotte simple. Fast training as ~47K weights.

  With: Double convolutions, BN
  Not with: Conv pooling

  https://www.kaggle.com/cdeotte/how-to-choose-cnn-architecture-mnist
  """
  # Warns (unused) sparsity input not tf.Input. Deotte..Sparse does not warn.

  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    cn1 = 32, (3, 3)
    pl1 = (2, 2)
    cn2 = 64, (3, 3)
    pl2 = (2, 2)
    den1 = 128
    drop = 0.4
    print('CNN {}: con:{} pl: {} con:{} pl:{} dense:{} drop:{:4.2f}'.format(
      type(self).__name__, cn1, pl1, cn2, pl2, den1, drop))

    if DEBUG: # print first 10 rows of first image in each batch
      f_ten = Lambda(
        lambda p: tf.Print(
          p[0], [p[1]], 'CNN image rows ', first_n=300,
          summarize=10))([image, util.tensor.LayerImgToStr()(f_ten)])

    # Conv 1 + pooling
    f_ten = Conv2D(cn1[0], cn1[1], use_bias=False)(f_ten)
    f_ten = BatchNormalization()(f_ten)
    f_ten = Activation('relu', name='relu-1-0')(f_ten)

    f_ten = Conv2D(cn1[0], cn1[1], use_bias=False, padding='same')(f_ten)
    f_ten = BatchNormalization()(f_ten)
    f_ten = Activation('relu', name='relu-1-1')(f_ten)

    f_ten = MaxPooling2D(pool_size=pl1)(f_ten)

    # Conv 2 + pooling
    f_ten = Conv2D(cn2[0], cn2[1], use_bias=False)(f_ten)
    f_ten = BatchNormalization()(f_ten)
    f_ten = Activation('relu', name='relu-2-0')(f_ten)

    f_ten = Conv2D(cn2[0], cn2[1], use_bias=False, padding='same')(f_ten)
    f_ten = BatchNormalization()(f_ten)
    f_ten = Activation('relu', name='relu-2-1')(f_ten)

    f_ten = MaxPooling2D(pool_size=pl1)(f_ten)

    # Flatten
    f_ten = Flatten()(f_ten)

    f_ten = Dense(den1, use_bias=True)(f_ten)
    f_ten = Activation('relu')(f_ten)

    f_ten = Dropout(drop)(f_ten)

    f_ten = Dense(NUM_LABELS, use_bias=True, name='logit')(f_ten)

    return f_ten

class DeotteConvPool(MnistBase):
  """Deotte with double conv, conv pool, BN, Dropout as per Deotte chosen arch.

  Their chosen arch uses
  Conv1            Pool1           Conv2           Pool2          Dense1     D2
  32C5             P2              64C5            P2             128        10
  [32C3-BN-32C3-BN 32C5S2-BN D.4] [64C3-BN-64C3-BN 64C5S2-BN D.4] 128 BN D.4 10

  With relu for conv and pooling conv layers and dense except the last.
  This class replicates that.

  They:
  - augment with: rotate 10, zoom 10, height/width shift .1
  - train 60k images, for 45 epochs, batch 64
  - optimizer="adam", loss="categorical_crossentropy"
  - callback annealer = LearningRateScheduler(lambda x: 1e-3 * 0.95 ** x)
  - get average accuracy 99.641% with standard deviation 0.047%.

  Refs:
  * Picking arch: www.kaggle.com/cdeotte/how-to-choose-cnn-architecture-mnist
  * Running for accuracy: www.kaggle.com/cdeotte/25-million-images-0-99757-mnist
    - 45 epochs 90/10 split  eval on test
  * https://github.com/cdeotte/MNIST-CNN-99.75/blob/master/CNN.ipynb
    - 30 epochs 90/10 split  eval on test

  * On MNIST as Deotte, 30 epochs 90/10,   99.560 acc, 0.089 sd, n=5

  * without LR scheduler: and with out aug
  * On Fashion, used as above w/ 50 epochs gives: error 7.47 std:  0.23
  """
  # Warns (unused) sparsity input not tf.Input. Deotte..Sparse does not warn.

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

    if DEBUG: # print first 10 rows of first image in each batch
      f_ten = Lambda(
        lambda p: tf.Print(
          p[0], [p[1]], 'CNN image rows ', first_n=300,
          summarize=10))([image, util.tensor.LayerImgToStr()(f_ten)])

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
    logit_tensor = Dense(NUM_LABELS, use_bias=True, name='logit')(f_ten)

    return logit_tensor


class DeotteConvPoolSparse(MnistBase):
  """Deotte with conv pool and sparsity for each convolution

  https://www.kaggle.com/cdeotte/how-to-choose-cnn-architecture-mnist"""
  def _create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor:
    """Build layer chain."""
    cn1 = 32, (3, 3)
    pl1 = 32, (2, 2)
    cn2 = 64, (3, 3)
    pl2 = 64, (2, 2)
    den1 = 128
    drop = 0.4
    print('CNN {}: con:{} pl: {} con:{} pl:{} dense:{} drop:{:4.2f}'.format(
      type(self).__name__, cn1, pl1, cn2, pl2, den1, drop))

    if DEBUG: # print first 10 rows of first image in each batch
      f_ten = Lambda(
        lambda p: tf.Print(
          p[0], [p[1]], 'CNN image rows ', first_n=300,
          summarize=10))([image, util.tensor.LayerImgToStr()(f_ten)])

    # Conv 1.1 and 1.2
    for sub in [1, 2]:
      lay = SpaConv2D(cn1[0], cn1[1], name=f'FS-Conv1.{sub}')
      f_ten, s_ten = lay([f_ten, s_ten])
      _d_print([f_ten, s_ten], f'FASHION out conv1.{sub}')
      f_ten = Activation('relu', name=f'F-Relu-1.{sub}')(f_ten)
      f_ten = BatchNormalization(name=f'F-Batnorm-1.{sub}')(f_ten)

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
      lay = SpaConv2D(cn2[0], cn2[1], name=f'FS-Conv2.{sub}')
      f_ten, s_ten = lay([f_ten, s_ten])
      _d_print([f_ten, s_ten], f'FASHION out conv2.{sub}')
      f_ten = Activation('relu', name=f'F-Relu-2.{sub}')(f_ten)
      f_ten = BatchNormalization(name=f'F-Batnorm-2.{sub}')(f_ten)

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
    logit_tensor = Dense(NUM_LABELS, use_bias=True, name='logit')(f_ten)

    return logit_tensor
