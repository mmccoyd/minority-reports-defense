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

@unique
class Part(Enum):
  """Detail partitions of the validation and test data. Numbers may change."""
  #train = 1
  valid = 2 # all the validation
  val1 = 3  # first half of validation
  val2 = 4  # second half of validation
  #test = 30
""" provide via offset
 OR BETTER
 just use the TRAIN/VAL/...
 else user has to pass some base or do subtract themself. which is wachy.
 so have a standard rule for computing and let each use that rule
 and implement the rule as a method in data
 that can handel the full set or just val/test parts of it.
  OR BETTER TWO
 have a PRED/PRED1/PRED2
"""

class PredStore(object):
  """Access point returned to user."""

  def __init__(self, store_base: str):
    self._store_base = store_base
    self._rep = None
    self._data = None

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


  def _get_part_slice(self, rep: int, part) -> slice:
    """Return part begin, end slice for VALID/VAL1/VAL2."""
    if self._rep != rep:
      self._load_rep(rep)
    # Get valid part midpoint
    val1_end = self.train_end + int((self.valid_end - self.valid_start) // 2)

    # Choose start, end by part
    if part == prediction.Part.valid:
      start, end = self.valid_start, self.valid_end
    elif part == prediction.Part.val1:
      start, end = self.valid_start, val1_end
    elif part == prediction.Part.val2:
      start, end = val1_end, self.valid_end
    else:
      raise ValueError("Bad part: {}".format(part))

    return slice(start, end)

  def get_pred(self, rep: int, part_slice: slice,
               all_pixel: bool = False) -> np.ndarray:
    """Return predictions array."""
    if self._rep != rep:
      self._load_rep(rep)

    # Find which array
    if all_pixel:
      name = _ALL_PIXEL.format(rep)
    else:
      name = _GRID.format(rep)

    return self._data[name][part_slice, :].astype(np.float32)
