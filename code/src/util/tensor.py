## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Functions that help in using tensorflow.
"""

from keras import backend as K
from keras.layers import Layer
import tensorflow as tf

CONS = tf.constant([' ', '.', 'x', 'X'])

class LayerImgToStr(Layer):
  """Convert image to rows of strings.
  """
  def call(self, inputs: tf.Tensor, **kwargs) -> tf.Tensor:
    """Return array of chars marking out image."""
    return img_to_str(inputs)

def img_to_str(inputs: tf.Tensor) -> tf.Tensor:
  """Return array of chars marking out image."""
  debug = False
  first = 30
  sumr = 90

  # Average channels
  mean = tf.reduce_mean(inputs, axis=-1, keep_dims=False)
  if debug:
    mean = tf.Print(
      mean, [K.shape(mean), mean], 'I mean ', first_n=first, summarize=sumr)

  # Discrete
  steps = tf.floor((mean + 0.5) * 3.9)
  if debug:
    steps = tf.Print(
      steps, [K.shape(steps), steps], 'I steps ', first_n=first, summarize=sumr)

  # Integers for indexes
  ind = tf.cast(steps, dtype=tf.int32)
  if debug:
    ind = tf.Print(
      ind, [K.shape(ind), ind], 'I ind ', first_n=first, summarize=sumr)

  # Density chars from above
  cha = tf.gather(CONS, ind)
  if debug:
    cha = tf.Print(
      cha, [K.shape(cha), cha], 'I cha ' + cha.dtype.name,
      first_n=first, summarize=sumr)

  # Condense rows
  joi = tf.reduce_join(cha, -1, separator='')
  if debug:
    joi = tf.Print(
      joi, [K.shape(joi), joi], 'I join inside row',
      first_n=first, summarize=sumr)

  # Separate rows by '|'
  joi2 = tf.reduce_join(joi, -1, separator='|')
  if debug:
    joi2 = tf.Print(
      joi2, [K.shape(joi2), joi2], 'I join cross rows',
      first_n=first, summarize=1)

  return joi2

def mask_to_str(inputs: tf.Tensor) -> tf.Tensor:
  """Return array of chars marking out mask with range [0, 1]."""
  debug = False
  first = 30
  sumr = 60

  # Average channels
  mean = tf.reduce_mean(inputs, axis=-1, keep_dims=False)
  if debug:
    mean = tf.Print(
      mean, [K.shape(mean), mean], 'M mean ', first_n=first, summarize=sumr)

  # Discrete
  steps = tf.floor(mean * 3.9)
  if debug:
    steps = tf.Print(
      steps, [K.shape(steps), steps], 'M steps ', first_n=first, summarize=sumr)

  # Integers for indexes
  ind = tf.cast(steps, dtype=tf.int32)
  if debug:
    ind = tf.Print(
      ind, [K.shape(ind), ind], 'M ind ', first_n=first, summarize=sumr)

  # Density chars from above
  cha = tf.gather(CONS, ind)
  if debug:
    cha = tf.Print(
      cha, [K.shape(cha), cha], 'M cha ' + cha.dtype.name,
      first_n=first, summarize=sumr)

  # Condense rows
  joi = tf.reduce_join(cha, -1, separator='')
  if debug:
    joi = tf.Print(
      joi, [K.shape(joi), joi], 'M join inside row',
      first_n=first, summarize=sumr)

  # leave rows apart, normal print separates with ' '

  return joi

def _d_print(inputs, name: str = 'Foo'):
  """Print shape of inputs, which is tensor or list of tensors."""
  is_list = isinstance(inputs, (list,))
  print('{}:   ({})'.format(name, 'List' if is_list else 'Single'))
  if not is_list:
    print('   ', inputs.dtype, inputs.shape, inputs.name)
  else:
    for ten in inputs:
      print('   ', ten.dtype, ten.shape, ten.name)
  print('', flush=True)
  return inputs


class debug_build(object):
  """Layer decorator logs build() input shape. `@debug_build(DEBUG)`"""
  def __init__(self, debug):
    self.debug = debug

  def __call__(self, f):
    def wrapped_f(*args):
      if self.debug:
        print('{} build() input_shape {}'.format(args[0].__class__.__name__, *args[1:]),
              flush=True)
      f(*args)
    return wrapped_f

class debug_call(object):
  """Layer decorator logs call() I/O shapes. `@debug_call(DEBUG)`"""
  def __init__(self, debug):
    self.debug = debug

  def __call__(self, f):
    def wrapped_f(*args):
      if self.debug:
        _d_print(*args[1:], '{} call() inputs'.format(args[0].__class__.__name__))
      ret = f(*args)
      if self.debug:
        _d_print(ret, '{} call() outputs'.format(args[0].__class__.__name__))
      return ret
    return wrapped_f

class debug_compute(object):
  """Layer decorator logs compute_output_shape() output. `@debug_compute(DEBUG)`"""
  def __init__(self, debug):
    self.debug = debug

  def __call__(self, f):
    def wrapped_f(*args):
      ret = f(*args)
      if self.debug:
        print('{} compute_output_shape() {}'.format(args[0].__class__.__name__, ret),
              flush=True)
      return ret
    return wrapped_f
