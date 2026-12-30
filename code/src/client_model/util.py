## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Useful methods. Such as common preprocessing."""

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import imagenet_utils
from tensorflow.keras.layers.experimental import preprocessing

@tf.function
def preprocess_to_zero_one(image: np.ndarray, label):
  """Process image: /255. -> [0, 1]."""
  image = tf.cast(image, tf.float32)
  image = image / 255.
  return image, label

@tf.function
def preprocess_imagenet(image: np.ndarray, label):
  """Process image: From [0 255] RGB -> BGR -> 0-center by channel for ImageNet
  """
  return imagenet_utils.preprocess_input(image, mode='caffe'), label


def augment_by_flip_rotate_zoom_crop(rows, cols):
  """Create augment that: flip rotate zoom crops."""
  def augment(image: tf.Tensor):
    """Flip Rotate(-0.02, 0.02) Zoom(-0.1, 0.1) Crop"""
    image = preprocessing.RandomFlip(mode='horizontal')(image, training=True)
    image = preprocessing.RandomRotation((-0.02, 0.02))(image, training=True)
    image = preprocessing.RandomZoom((-0.1, 0.1))(image, training=True)
    image = preprocessing.RandomCrop(rows, cols)(image, training=True)
    return image
  return augment

def augment_by_crop(rows, cols):
  """Create augment that: crops."""
  def augment(image: tf.Tensor):
    """Crop to rows cols randomly"""
    image = preprocessing.RandomCrop(rows, cols)(image, training=True)
    return image
  return augment
