## Copyright (C) 2018, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Debugging Layer uses its second input to multiply by first input.
"""

import tensorflow as tf
from tensorflow.keras.layers import Layer

from lib.util.tensor import debug_build, debug_call, debug_compute

DEBUG = True

class Eat(Layer):
  """
  eat = Eat()([feature, sparsity])    # -> feature
  """
  def __init__(self, **kwargs):
    super(Eat, self).__init__(**kwargs)

  @debug_build(DEBUG)
  def build(self, input_shape):
    super(Eat, self).build(input_shape)

  @debug_call(DEBUG)
  def call(self, inputs):
    # Split inputs
    feature, ones,  = tuple(inputs)

    return tf.multiply(feature, tf.cast(ones, dtype=tf.float32))

  @debug_compute(DEBUG)
  def compute_output_shape(self, input_shape):
    # split shape
    feature_shape, sparse_shape = tuple(input_shape)

    return feature_shape

  #def get_config(self):
