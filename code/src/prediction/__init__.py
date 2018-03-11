## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Access to predictions on validation images.
"""

from contextlib import contextmanager, redirect_stdout
import os.path
import numpy as np  # for typing

import data  # for data.Part type
import prediction

def get_store(store_base: str):
  """Factory for prediction store."""
  return prediction.PredStore(store_base)


_FILE = 'preds{}.npz'
_ALL_PIXEL = 'all_pixel'
_GRID = 'grid'

class PredStore(object):
  """Access point returned to user."""

  def __init__(self, store_base: str):
    self._store_base = store_base
    self._rep = None
    self._data = None
    self._val1_end = None
    self._val2_end = None

  @contextmanager
  def create_repetition(self, rep: int):
    """Create log for next experiment repetition. Redirect stdout there."""
    self.current_rep = rep
    with open(os.path.join(self._store_base, 'pred_log{}.txt'.format(rep)),
              'w') as f:
      with redirect_stdout(f):
        yield

  def save_pred(self, rep: int, all_pixel, grid):
    """Save all pixel and grid prediction arrays."""
    res_dict = {}
    res_dict[_ALL_PIXEL] = all_pixel
    res_dict[_GRID] = grid
    np.savez_compressed(os.path.join(self._store_base, _FILE.format(rep)),
                        **res_dict)

  def _load_rep(self, rep: int):
    """Helper to load this repetitions data."""
    # Load predictions array
    self._data = np.load(os.path.join(self._store_base, _FILE.format(rep)))

    # Debug
    #print(self._data[_ALL_PIXEL.format(0)].shape)
    #print(self._data[_GRID.format(0)].shape)

    # Decide on Val1/Val2 split point by finding number in all_pixel0
    shape = self._data[_ALL_PIXEL.format(0)].shape
    self._val1_end = int(shape[0] // 2)
    self._val2_end = self._val1_end * 2

  def get_pred(self, rep: int, part: data.Part,
               all_pixel: bool = False) -> np.ndarray:
    """Return predictions array."""
    if self._rep != rep:
      self._load_rep(rep)

    # Find values range
    if part == data.Part.val1:
      start, end = 0, self._val1_end
    elif part == data.Part.val2:
      start, end = self._val1_end, self._val2_end
    else:
      raise ValueError("Bad part: {}".format(part))

    # Find which array
    if all_pixel:
      name = _ALL_PIXEL.format(rep)
    else:
      name = _GRID.format(rep)

    return self._data[name][start:end, :].astype(np.float32)
