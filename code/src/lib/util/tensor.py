## Copyright (C) 2017, 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Functions that help in using tensorflow.
"""

import wrapt  # Better decorator utils than functools

import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.layers import Layer

CONS = tf.constant([' ', '.', 'x', 'X'])

class LayerImgToStr(Layer):
  """Convert image to rows of strings.
  """
  def call(self, inputs: tf.Tensor, **_kwargs) -> tf.Tensor:
    """Return array of chars marking out image."""
    return img_to_str(inputs)

def img_to_str(inputs: tf.Tensor) -> tf.Tensor:
  """Return array of chars marking out image."""
  debug = False
  first = 30
  sumr = 90

  # Average channels
  mean = tf.reduce_mean(inputs, axis=-1, keepdims=False)
  if debug:
    mean = tf.compat.v1.Print(
      mean, [K.shape(mean), mean], 'I mean ', first_n=first, summarize=sumr)

  # Discrete
  steps = tf.floor((mean + 0.5) * 3.9)
  if debug:
    steps = tf.compat.v1.Print(
      steps, [K.shape(steps), steps], 'I steps ', first_n=first, summarize=sumr)

  # Integers for indexes
  ind = tf.cast(steps, dtype=tf.int32)
  if debug:
    ind = tf.compat.v1.Print(
      ind, [K.shape(ind), ind], 'I ind ', first_n=first, summarize=sumr)

  # Density chars from above
  cha = tf.gather(CONS, ind)
  if debug:
    cha = tf.compat.v1.Print(
      cha, [K.shape(cha), cha], 'I cha ' + cha.dtype.name,
      first_n=first, summarize=sumr)

  # Condense rows
  joi = tf.strings.reduce_join(cha, axis=-1, separator='')
  if debug:
    joi = tf.compat.v1.Print(
      joi, [K.shape(joi), joi], 'I join inside row',
      first_n=first, summarize=sumr)

  # Separate rows by '|'
  joi2 = tf.strings.reduce_join(joi, axis=-1, separator='|')
  if debug:
    joi2 = tf.compat.v1.Print(
      joi2, [K.shape(joi2), joi2], 'I join cross rows',
      first_n=first, summarize=1)

  return joi2

def mask_to_str(inputs: tf.Tensor) -> tf.Tensor:
  """Return array of chars marking out mask with range [0, 1]."""
  debug = False
  first = 30
  sumr = 60

  # Average channels
  mean = tf.reduce_mean(inputs, axis=-1, keepdims=False)
  if debug:
    mean = tf.compat.v1.Print(
      mean, [K.shape(mean), mean], 'M mean ', first_n=first, summarize=sumr)

  # Discrete
  steps = tf.floor(mean * 3.9)
  if debug:
    steps = tf.compat.v1.Print(
      steps, [K.shape(steps), steps], 'M steps ', first_n=first, summarize=sumr)

  # Integers for indexes
  ind = tf.cast(steps, dtype=tf.int32)
  if debug:
    ind = tf.compat.v1.Print(
      ind, [K.shape(ind), ind], 'M ind ', first_n=first, summarize=sumr)

  # Density chars from above
  cha = tf.gather(CONS, ind)
  if debug:
    cha = tf.compat.v1.Print(
      cha, [K.shape(cha), cha], 'M cha ' + cha.dtype.name,
      first_n=first, summarize=sumr)

  # Condense rows
  joi = tf.strings.reduce_join(cha, axis=-1, separator='')
  if debug:
    joi = tf.compat.v1.Print(
      joi, [K.shape(joi), joi], 'M join inside row',
      first_n=first, summarize=sumr)

  # leave rows apart, normal print separates with ' '

  return joi

def _d_print(inputs, name: str = 'Foo'):
  """Print shape of inputs, which is tensor or list of tensors."""
  is_list = isinstance(inputs, (list, tuple))
  print('{}:   ({})'.format(name, 'List' if is_list else 'Single'))
  if is_list:
    for ten in inputs:
      print('   ', ten.dtype, ten.shape, flush=True)
  else:
    print('   ', inputs.dtype, inputs.shape, '     ', type(inputs), flush=True)
  print('', flush=True)
  return inputs


def debug_build(enabled: bool):
  """Decorator logs Layer.build() input shape. `@debug_build(DEBUG)`"""
  @wrapt.decorator(enabled=enabled)
  def wrapper(wrapped, instance, args, kwargs):
    if isinstance(args, list):
      argprep = [s.as_list() for s in args[0]]
    else:
      argprep = args
    print(f'{instance.name:<20} build'
          ' inputs {}'.format(argprep) +
          '            '
          f' {instance.__class__.__name__:<30}'
          f' (in {instance.__class__.__module__})',
          flush=True)
    return wrapped(*args, **kwargs)
  return wrapper

def debug_call(enabled: bool):
  """Decorator logs Layer.call() I/O shapes. `@debug_call(DEBUG)`"""
  @wrapt.decorator(enabled=enabled)
  def wrapper(wrapped, instance, args, kwargs):
    _d_print(*args,
             f'{instance.name:<20} inputs                 '
             f' {instance.__class__.__name__:<30}'
             f' (in {instance.__class__.__module__})')
    ret = wrapped(*args, **kwargs)
    _d_print(ret,
             f'{instance.name:<20} outputs                '
             f' {instance.__class__.__name__:<30}')
    return ret
  return wrapper

def debug_compute(enabled: bool):
  """Decorator logs compute_output_shape output. `@debug_compute(DEBUG)`"""
  @wrapt.decorator(enabled=enabled)
  def wrapper(wrapped, instance, args, kwargs):
    print('{} compute_output_shape() (in {}) input  {}'.format(
      instance.__class__.__name__, instance.__class__.__module__,
      *args), flush=True)
    ret = wrapped(*args, **kwargs)
    print('{} compute_output_shape() output {}'.format(
      instance.__class__.__name__, ret), flush=True)
    return ret
  return wrapper
