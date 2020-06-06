## Copyright (C) 2018, 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Stream random coordinate pairs. From dummy input."""

from typing import Tuple

import numpy as np

import tensorflow as tf
from tensorflow.keras.layers import Layer

from lib.util.tensor import _d_print, debug_build, debug_call, debug_compute

DEBUG = False

class Coords(Layer):
  """Create random 2D coordinates, [0..size-1], from dummy input.

  ONLY random currently. Used to do fixed as well, but commented out for now.

  If coord is:
  * None: stream random coordinate pairs  (the default)
  * Fixed: stream it

  Input tensor is dummy stream, of images, used to trigger coords production.

  # Usage

  - Random coords(s) to train model
  - Fixed coord(s) to create prediction grid

  # Example
  ```
    lay_coords = Coords(sess, 21)(dummy_input)
    lay_sp_masks = SparseLayer((28, 28, 1), 8)(lay_coords)  -> sparse_masks
  ```
  """
  def __init__(self,
               #sess: tf.Session,
               size: int,
               **kwargs):
    """Save range of rows, columns."""
    super(Coords, self).__init__(**kwargs)
    if DEBUG:
      print('Coords __init__() size:', size)

    # Save args
    self.size = size
    #self.sess = sess  # to update variable

    # Variable for fixed sparsity
    #self.var_fixed = tf.contrib.eager.Variable(False) # bool
    #self.var_coord = tf.contrib.eager.Variable((0, 0)) # (int, int)

    # Placeholder to update variable
    #self.assign_fixed = tf.placeholder(np.bool, shape=())
    #self.assign_coord = tf.placeholder(np.int32, shape=(2,))

  @debug_build(DEBUG)
  def build(self, _dummy_input_shape):
    """Ignore input shape.""" # We have just to add debugging
    super(Coords, self).build(_dummy_input_shape)

  #def update(self, fixed: bool, coord: Tuple):
  #  """Set if coords is fixed, and, if fixed, its location."""
  #  self.sess.run([tf.assign(self.var_fixed, self.assign_fixed),
  #                 tf.assign(self.var_coord, self.assign_coord),],
  #                {self.assign_fixed: fixed,
  #                 self.assign_coord: coord,})

  #@debug_call(DEBUG)
  @tf.function
  def call(self, dummy_inputs):
    #def fun(_dummy):
    #  """Return a coord set for each dummy input."""
    #  _d_print(_dummy, 'Coords call fun inputs')
    #return tf.cond(
    #  self.var_fixed,
    #  lambda: self.var_coord,
    #  lambda: tf.random_uniform([2], minval=0, maxval=self.size,
    #                                  dtype=tf.int32)
    #)

    # Sparse map for each input coords
    return tf.map_fn(
      lambda x: tf.random.uniform([2], maxval=self.size, dtype=tf.int32),
      dummy_inputs, dtype=tf.int32, name='coords')


  @debug_compute(DEBUG)
  def compute_output_shape(self, _dummy_input_shape):
    """Ignore input shape, result shape should be tensor of row, col."""
    return (None, 2)

  def get_config(self):
    config = super(Coords, self).get_config()
    config.update({'size': self.size})
    return config
