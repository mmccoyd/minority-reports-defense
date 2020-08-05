## Copyright (C) 2019, 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Stream sparsity mask based on input corner location. Using tf.roll."""

from typing import Tuple, Dict

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer

from lib.util.tensor import _d_print, debug_build, debug_call, debug_compute

DEBUG = False

class SparseLayer(Layer):
  """Generate mask with square sparse area, at corner from input.

  Init with mask shape side length of square sparse area.
  Init args:
  - feature_shape [rows, cols, channel] (channel is ignored)
  - occlude_size: int

  Call expects input of integer tensor specifying top left corner. (row, col)
  Call args:
  - corner: Occlude top left. Range [-(occlude_size - 1), mask_size - 1]

  Corner is allowed to run the occlude partialy off the visible mask.
  To be the most general, we support running the occlude all but one pixel off.
  Minority Reports should only nead to run off two strides, not also the patch.

  So:
  - Occlude is requested with corner range [-(occlude_size - 1), mask_size - 1]
     instead of [0, mask_size - 1].
  - Two coord systems: outside and inside. inside = outside + offset
     where offset = occlude_size - 1.
  - Underlying mask size is: mask_size + 2 * offset
  - Center part is then returned

  ```
  sparse_lay = SparseLayer((32, 32, 3), 7)
  mask_ten = sparse_lay(corner_ten)   # `[None, 2]` -> `[None, 32, 32, 1]`
  ```

  Internals: Uses roll. Times on CPU: roll(2D) 93s, roll(roll()) 95s
  """
  def __init__(self,
               feature_shape: Tuple[int, int, int], # image size: row, col, chan
               occlude_sz: int, # size of the sparse area
               **kwargs):
    """Stores args, makes mask template.

    Arg feature shape is trimmed to one channel, [rows, cols, chan].
    """
    super().__init__(**kwargs)
    rows, cols, _ = feature_shape
    self.mask_shape = (rows, cols, 1)
    self.occlude_sz = occlude_sz
    self.mask = self._make_mask()
    print('SparseLayer', rows, cols, occlude_sz, self.offset)

  def _make_mask(self) -> tf.Tensor:
    """Returns new mask template, for self feature_shape and occlude_size."""
    # Array of ones, zeroed with patch at outside top left corner (0, 0)

    # Figure sizes
    rows, cols, _ = self.mask_shape
    self.offset = tf.constant(self.occlude_sz - 1)  # outside + offset = inside
    self.base_shape = (rows + 2 * self.offset, cols + 2 * self.offset, 1)

    # Make base mask and clear occlude area
    mask = np.ones(self.base_shape, dtype=np.float32)
    mask[self.offset:self.offset+self.occlude_sz,
         self.offset:self.offset+self.occlude_sz,
         :] = 0.0
    return tf.constant(mask, dtype=tf.float32, name='mask_tmpl')

  def set_occlude_sz(self, occlude_sz: int) -> None:
    """Set occlude area size."""
    self.occlude_sz = occlude_sz
    self.mask = self._make_mask()

  @debug_build(DEBUG)
  def build(self, input_shape) -> None:
    """Does nothing."""
    super().build(input_shape)

  @tf.function
  def call(self, corner) -> tf.Tensor:
    """Yields mask occluding from corner to + occlude_size."""
    corner = corner + tf.constant(0)
    #print('corner', corner, flush=True)

    rolled = tf.map_fn(lambda cor: tf.roll(self.mask, shift=cor, axis=(0, 1)),
                       corner, fn_output_signature=tf.float32, name='sparsemap')
    #print('Rolled', tf.cast(tf.squeeze(rolled), dtype=tf.uint8))

    sliced = rolled[:,
                    self.offset:self.offset+self.mask_shape[0],
                    self.offset:self.offset+self.mask_shape[1],
                    :]
    #print('Sliced', tf.cast(tf.squeeze(sliced), dtype=tf.uint8))

    return sliced

  @debug_compute(DEBUG)
  def compute_output_shape(self, input_shape) -> Tuple:
    """Ignores input, returns mask shape."""
    return (None,) + self.mask_shape

  def get_config(self) -> Dict:
    """Returns dict of parameters."""
    config = {'feature_shape': self.mask_shape,
              'occlude_sz': self.occlude_sz,}
    base_config = super().get_config()
    return dict(list(base_config.items()) + list(config.items()))

  def __repr__(self):
    return (super().__repr__() +
            self.__class__.__qualname__ + '\n'
            f'  Mask shape: {self.mask_shape}   {type(self.mask_shape)}\n'
            f'  Occlude size: {self.occlude_sz}     {type(self.occlude_sz)}\n'
            f'  Offset: {self.offset}      {type(self.offset)}\n'
            f'  Base shape: {self.base_shape}   {type(self.base_shape)}\n'
            f'  Mask:  {type(self.mask)}\n'
            f'{tf.cast(tf.squeeze(self.mask), dtype=tf.uint8)}\n')
