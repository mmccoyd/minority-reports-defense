## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Print status and shapes info. Returns bools."""

import tensorflow as tf
from tensorflow.keras.layers import Layer

#from lib.util.tensor import _d_print, debug_build, debug_call, debug_compute

DEBUG = True

class Debug(Layer):
  """Print stutus and shapes. Feed true as output for each input.

  # Example
  ```
    lay_true = TrueLayer()(image_placeholder)
    lay_corner = CornerLayer(21)(lay_true)  -> coords for corners
  ```
  """
  def __init__(self, **kwargs):
    """Print status. Pass args to parent."""
    super(Debug, self).__init__(**kwargs)
    print('Debug __init__({})'.format(kwargs), flush=True)

  def build(self, _dummy_input_shape) -> None:
    """Print arg."""
    print('Debug build({})'.format(input_shape), flush=True)
    super(Debug, self).build(_dummy_input_shape)

  def call(self, inputs):
    def fun(_dummy):
      """Return a true for each dummy input."""
      _d_print(_dummy, 'Debug call fun inputs')
      return True

    inputs = tf.Print

    # Sparse map for each input true
    return tf.map_fn(fun, dummy_inputs, dtype=tf.bool, name='true')

  def compute_output_shape(self, _dummy_input_shape):
    """Ignore input shape, result shape should be tensor of True's"""
    return (None, 1)

  def get_config(self):
    return super(Debug, self).get_config()
