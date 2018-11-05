## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Layer creates true for each input."""

import tensorflow as tf
from keras.engine import Layer

from util.tensor import _d_print, debug_build, debug_call, debug_compute

DEBUG = True

class TrueLayer(Layer):
  """Create true as output for each input.

  # Example
  ```
    lay_true = TrueLayer()(image_placeholder)
    lay_corner = CornerLayer(21)(lay_true)  -> coords for corners
  ```
  """
  def __init__(self, **kwargs):
    """Pass args to parent."""
    super(TrueLayer, self).__init__(**kwargs)
    if DEBUG:
      print('TrueLayer __init__()')

  @debug_build(DEBUG)
  def build(self, _dummy_input_shape):
    """Ignore input shape."""
    pass

  @debug_call(DEBUG)
  def call(self, dummy_inputs):
    def fun(_dummy):
      """Return a true for each dummy input."""
      _d_print(_dummy, 'TrueLayer call fun inputs')
      return True

    # Sparse map for each input true
    return tf.map_fn(fun, dummy_inputs, dtype=tf.bool, name='true')

  @debug_compute(DEBUG)
  def compute_output_shape(self, _dummy_input_shape):
    """Ignore input shape, result shape should be tensor of True's"""
    return (None, 1)

  def get_config(self):
    return super(TrueLayer, self).get_config()
