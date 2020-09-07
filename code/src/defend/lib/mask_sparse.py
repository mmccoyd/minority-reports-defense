## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Stream masks with zeroed squares based on input locations. Using tf.roll."""

from typing import Tuple, Dict, Sequence, Union

import numpy as np
import tensorflow as tf
from tensorflow import debugging
from tensorflow.keras import layers

from lib.util.tensor import debug_build, debug_compute

DEBUG = False

class MaskSparseAbstract(layers.Layer):
  """Abstract base class to generate mask with zeroed area at input location."""
  def __init__(self,
               feature_shape: Union[Sequence[int], tf.TensorShape],# [r,] c, ch
               zero_sz: int, # size of the zeroed area
               **kwargs):
    """Abstract base class initializes shapes and creates mask of all ones."""
    super().__init__(**kwargs)
    self.mask_shape = tf.TensorShape(feature_shape[:-1] + (1,)) # what user sees
    self.zero_sz = zero_sz
    self.offset = self.zero_sz - 1  # outside + offset = inside

    # Shape: expand pixel dimensions for edge offsets; use one channel
    self.base_shape = tf.TensorShape([dim + 2 * self.offset
                                      for dim in self.mask_shape[:-1]]) + (1,)

    # Mask of all ones, np.ndarray so children can zero part of it
    self.mask = np.ones(self.base_shape, dtype=np.float32)

  @debug_build(DEBUG)
  def build(self, input_shape) -> None:
    """Does nothing."""
    super().build(input_shape)

  @debug_compute(DEBUG)
  def compute_output_shape(self, input_shape) -> tf.TensorShape:
    """Ignores input, returns mask shape."""
    return (None,) + self.mask_shape

  def get_config(self) -> Dict:
    """Returns dict of parameters."""
    config = {'feature_shape': self.mask_shape,
              'zero_sz': self.zero_sz,}
    base_config = super().get_config()
    return dict(list(base_config.items()) + list(config.items()))

  def __repr__(self):
    offset = self.offset
    zero = self.zero_sz
    slice_pre = slice(0, offset)
    slice_zone = slice(offset, offset + zero)
    slice_rest = slice(offset + zero, self.mask.shape[0])
    pre = tf.cast(tf.squeeze(self.mask[slice_pre]), tf.uint8)
    zone = tf.cast(tf.squeeze(self.mask[slice_zone]), tf.uint8)
    rest = tf.cast(tf.squeeze(self.mask[slice_rest]), tf.uint8)

    positions  = np.mod(np.concatenate((np.array(range(offset, 0, -1)),
                                        np.array(range(self.mask_shape[0])),
                                        np.array(range(offset)),
                                        )),
                        10)
    return (super().__repr__() +
            self.__class__.__qualname__ + '\n'
            f'  Mask shape: {self.mask_shape}   {type(self.mask_shape)}\n'
            f'  Zeroed area size: {self.zero_sz}     {type(self.zero_sz)}\n'
            f'  Offset: {self.offset}      {type(self.offset)}\n'
            f'  Base shape: {self.base_shape}   {type(self.base_shape)}\n'
            f'  Mask:  {type(self.mask)}\n'
            #f'{tf.cast(tf.squeeze(self.mask), tf.uint8)}\n'
            #f'{positions}\n'
            #f'{slice_pre.start, slice_pre.stop} is {pre}\n'
            #f'     {slice_zone.start, slice_zone.stop} is {zone}\n'
            #f'          {slice_rest.start, slice_rest.stop} is {rest}\n'
    )


class MaskSparse1D(MaskSparseAbstract):
  """Generate 1D mask. The 1D class is just for easier testing.

    Example:
    >>> layer = MaskSparse1D(feature_shape=(8, 3), zero_sz=4)

    >>> tensor = layer([-3, 0, 2, 4, 7])
    >>> [tensor.shape, tensor.dtype]
    [TensorShape([5, 8, 1]), tf.float32]

    >>> tf.squeeze(tensor)
    <tf.Tensor: shape=(5, 8), dtype=float32, numpy=
    array([[0., 1., 1., 1., 1., 1., 1., 1.],
           [0., 0., 0., 0., 1., 1., 1., 1.],
           [1., 1., 0., 0., 0., 0., 1., 1.],
           [1., 1., 1., 1., 0., 0., 0., 0.],
           [1., 1., 1., 1., 1., 1., 1., 0.]], dtype=float32)>
  """
  def __init__(self,
               feature_shape: Union[Tuple[int, int], tf.TensorShape],# col, chan
               zero_sz: int, # size of the sparse area
               **kwargs):
    # Inputs: convert and check
    feature_shape = tf.TensorShape(feature_shape)
    debugging.assert_equal(feature_shape.rank, 2)

    super().__init__(feature_shape, zero_sz, **kwargs)

    # Zero segment at offset left corner (offset)
    self.mask[self.offset:self.offset+self.zero_sz,
              :] = 0.0
    self.mask = tf.constant(self.mask, dtype=tf.float32, name='mask_template')

  @tf.function
  def call(self, inputs, **kwargs) -> tf.Tensor:
    """Yields mask zeroed from corner to corner + zero_size. Ignores kwargs."""
    del kwargs # Unused
    corner = tf.convert_to_tensor(inputs)
    rolled = tf.map_fn(lambda cor: tf.roll(self.mask, shift=cor, axis=(0)),
                       corner, fn_output_signature=tf.float32, name='sparsemap')
    sliced = rolled[:,
                    self.offset:self.offset+self.mask_shape[0],
                    :]
    return sliced


class MaskSparse2D(MaskSparseAbstract):
  """Generate 2D mask with zeroed square at corner from input, with one channel.

  Init with mask shape side length of square zeroed area.
  Init args:
  - feature_shape [rows, cols, channel] (channel is ignored)
  - zero_size: Side length of the square zeroed area. Integer.

  Call expects input of integer tensor specifying top left corner. (row, col)
  Call args:
  - corner: Zero top left. Range [-(zero_size - 1), mask_size - 1]

  Corner is allowed to run the zeroed area partialy off the visible mask.
  To be most general, we support running the zeroed area all but one pixel off.
  Minority Reports should only nead to run off two strides, not also the patch.

  So:
  - Zero area is requested with corner range
    [-(zero_size - 1), mask_size - 1] instead of [0, mask_size - 1].
  - Two coord systems: outside and inside. inside = outside + offset
     where offset = zero_size - 1.
  - Underlying mask size is: mask_size + 2 * offset
  - Center part is then returned

  Example:
    >>> layer = MaskSparse2D(feature_shape=(8, 8, 3), zero_sz=4)

    >>> tensor = layer([(-3, -2), (2, 2), (7, 6)])
    >>> [tensor.shape, tensor.dtype]
    [TensorShape([3, 8, 8, 1]), tf.float32]

    >>> tf.squeeze(tensor)            #doctest: +NORMALIZE_WHITESPACE
    <tf.Tensor: shape=(3, 8, 8), dtype=float32, numpy=
    array([[[0., 0., 1., 1., 1., 1., 1., 1.],
            [1., 1., 1., 1., 1., 1., 1., 1.],
            [1., 1., 1., 1., 1., 1., 1., 1.],
            [1., 1., 1., 1., 1., 1., 1., 1.],
            [1., 1., 1., 1., 1., 1., 1., 1.],
            [1., 1., 1., 1., 1., 1., 1., 1.],
            [1., 1., 1., 1., 1., 1., 1., 1.],
            [1., 1., 1., 1., 1., 1., 1., 1.]],
           [[1., 1., 1., 1., 1., 1., 1., 1.],
            [1., 1., 1., 1., 1., 1., 1., 1.],
            [1., 1., 0., 0., 0., 0., 1., 1.],
            [1., 1., 0., 0., 0., 0., 1., 1.],
            [1., 1., 0., 0., 0., 0., 1., 1.],
            [1., 1., 0., 0., 0., 0., 1., 1.],
            [1., 1., 1., 1., 1., 1., 1., 1.],
            [1., 1., 1., 1., 1., 1., 1., 1.]],
           [[1., 1., 1., 1., 1., 1., 1., 1.],
            [1., 1., 1., 1., 1., 1., 1., 1.],
            [1., 1., 1., 1., 1., 1., 1., 1.],
            [1., 1., 1., 1., 1., 1., 1., 1.],
            [1., 1., 1., 1., 1., 1., 1., 1.],
            [1., 1., 1., 1., 1., 1., 1., 1.],
            [1., 1., 1., 1., 1., 1., 1., 1.],
            [1., 1., 1., 1., 1., 1., 0., 0.]]], dtype=float32)>
  """
  def __init__(self,
               feature_shape: Union[Tuple[int, int, int], tf.TensorShape],#r c c
               zero_sz: int, # size of the zeroed area
               **kwargs):
    # Inputs: convert and check
    feature_shape = tf.TensorShape(feature_shape)
    debugging.assert_equal(feature_shape.rank, 3)

    super().__init__(feature_shape, zero_sz, **kwargs)

    # Zero square at offset top left corner (offset, offset)
    self.mask[self.offset:self.offset+self.zero_sz,
              self.offset:self.offset+self.zero_sz,
              :] = 0.0
    self.mask = tf.constant(self.mask, dtype=tf.float32, name='mask_template')

  @tf.function
  def call(self, inputs, **kwargs) -> tf.Tensor:
    """Batch of masks zeroed from input corners to +zero_size. Ignores kwargs.
    """
    del kwargs # Unused
    corner = tf.convert_to_tensor(inputs)
    rolled = tf.map_fn(lambda cor: tf.roll(self.mask, shift=cor, axis=(0, 1)),
                       corner, fn_output_signature=tf.float32, name='sparsemap')
    sliced = rolled[:,
                    self.offset:self.offset+self.mask_shape[0],
                    self.offset:self.offset+self.mask_shape[1],
                    :]
    return sliced
