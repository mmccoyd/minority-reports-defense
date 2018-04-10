## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Access to predictions on validation images.

Saves a dict of all_pixel and grid predictions for each rep.

Loads those then asked.

Access which part of the validation prediction by an enum {valid|val1|val2}.
"""

from contextlib import contextmanager, redirect_stdout
import os.path
import numpy as np  # for typing

import data  # for data.Part type
import prediction

def get_store(store_base: str):
  """Factory for prediction store."""
  return prediction.PredStore(store_base)

class Part(object):
  """Detail partitions of the validation and test data. Numbers may change."""
  valid = 2 # all the validation
  val1 = 3  # first half of validation
  val2 = 4  # second half of validation

class PredStore(object):
  """Access point returned to user."""

  def __init__(self, store_base: str):
    self._store_base = store_base
    self._rep = None
    self._data = None

  @contextmanager
  def create_repetition(self, rep: int):
    """Create log for next experiment repetition. Redirect stdout there."""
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
    # Find its length
    self._valid_start = 0
    self._valid_end = self._data[_ALL_PIXEL].shape[0]

  def _get_part_slice(self, rep: int, part) -> slice:
    """Return part begin, end slice for VALID/VAL1/VAL2."""
    if self._rep != rep:
      self._load_rep(rep)
    # Get valid part midpoint
    val1_end = int((self._valid_end - 0) // 2)

    # Choose start, end by part
    if part == prediction.Part.valid:
      start, end = self._valid_start, self._valid_end
    elif part == prediction.Part.val1:
      start, end = self._valid_start, val1_end
    elif part == prediction.Part.val2:
      start, end = val1_end, self._valid_end
    else:
      raise ValueError("Bad part: {}".format(part))

    return slice(start, end)

  def get_pred(self, rep: int, part_enum: int,
               all_pixel: bool = False) -> np.ndarray:
    """Return predictions array."""
    # Load rep if not on it
    if self._rep != rep:
      self._load_rep(rep)

    # Find which array and slice
    if all_pixel:
      name = _ALL_PIXEL.format(rep)
    else:
      name = _GRID.format(rep)
    part_slice = self._get_part_slice(rep, part_enum)

    # Return data
    return self._data[name][part_slice, :].astype(np.float32)


###
# Internal storage details

_FILE = 'preds{}.npz'
_ALL_PIXEL = 'all_pixel'
_GRID = 'grid'
