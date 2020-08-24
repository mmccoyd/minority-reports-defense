## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Models for the MNIST dataset."""

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers.experimental import preprocessing

import client_model

INPUT_SIZE = 28
CHANNELS = 1
NUM_LABELS = 10

@tf.function
def expected_data_preprocess(image: np.ndarray, label):
  """Divide by 255"""
  return tf.cast(image, tf.float32) / 255.0, label

#@tf.function
def expected_data_augment(image: tf.Tensor):
  """Rotate(-0.2, 0.02), zoom(-0.1, 0.1), Translate(0.1, 0.1, constant)"""
  image = preprocessing.RandomRotation((-0.02, 0.02))(image)
  image = preprocessing.RandomZoom((-0.1, 0.1))(image)
  image = preprocessing.RandomTranslation(0.1, 0.1, fill_mode='constant')(image)
  return image

class MnistBase(client_model.Base):
  """Base for MNIST CNNs. Defines input_shape. Children define layer logic."""
  # pylint: disable=too-many-ancestors, too-few-public-methods

  def __init__(self, input_size: int = INPUT_SIZE):
    """Pass shape to parent using input_size and mnist.CHANNELS."""
    super().__init__((input_size, input_size, CHANNELS))
    self.m_input_size = input_size

  @classmethod
  def mr_expected_data_preprocess(cls):
    return expected_data_preprocess

  @classmethod
  def mr_expected_data_augment(cls):
    return expected_data_augment

  def get_config(self):
    config = {'input_size': self.m_input_size}
    base_config = super().get_config()
    return dict(list(base_config.items()) + list(config.items()))
