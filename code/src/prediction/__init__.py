## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Store or retrieve grid or all_pixel predicts, benign or attack, at store_base.

Saves a dict of all_pixel and grid predictions for each rep.

Loads those when asked.

Access which part of the predictions by an enum {whole|half1|half2}.
"""

from contextlib import contextmanager, redirect_stdout
from typing import Tuple
import os.path

import numpy as np  # for typing

import prediction
import prediction.store_target

def get_store(store_base: str):
  """Factory for prediction store."""
  return prediction.PredStore(store_base)

def get_target_store(store_base: str):
  """Factory for target store."""
  return prediction.store_target.PredTargetStore(store_base)



class Part(object):
  """Detail partitions of the prediction data. Numbers may change."""
  whole = 2 # all the predictions
  half1 = 3  # first half of predictions
  half2 = 4  # second half of predictions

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

  def save_pred(self, rep: int, names=None,
                all_pixel=None, occlude_trained=None, grid=None):
    """Save all pixel, grid prediction, and name arrays."""
    res_dict = {}
    if names is not None:
      res_dict[_NAME] = names
    if all_pixel is not None:
      res_dict[_ALL_PIXEL] = all_pixel
    if occlude_trained is not None:
      res_dict[_OCCLUDE_TRAINED] = occlude_trained
    if grid is not None:
      res_dict[_GRID] = grid
    np.savez_compressed(os.path.join(self._store_base, _FILE.format(rep)),
                        **res_dict)

  def _load_rep(self, rep: int):
    """Helper to load this repetitions data."""
    # Load predictions array
    self._data = np.load(os.path.join(self._store_base, _FILE.format(rep)))
    # Find its length
    self._whole_start = 0
    self._whole_end = self._data[_ALL_PIXEL].shape[0]
    print('name shape', self._data[_NAME].shape)

  def _get_part_slice(self, rep: int, part: int) -> slice:
    """Return part begin, end slice for WHOLE/HALF1/HALF2."""
    if self._rep != rep:
      self._load_rep(rep)
    # Get prediction part midpoint
    half1_end = int((self._whole_end - 0) // 2)

    # Choose start and end by part
    if part == prediction.Part.whole:
      start, end = self._whole_start, self._whole_end
    elif part == prediction.Part.half1:
      start, end = self._whole_start, half1_end
    elif part == prediction.Part.half2:
      start, end = half1_end, self._whole_end
    else:
      raise ValueError("Bad part: {}".format(part))

    return slice(start, end)

  def get_pred(self, rep: int, part_enum: int,
               occlude_trained: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Return tuple (prediction array, names)"""
    # Load rep if not on it
    if self._rep != rep:
      self._load_rep(rep)

    # Find which array and slice
    pred = _OCCLUDE_TRAINED if occlude_trained else _GRID
    part_slice = self._get_part_slice(rep, part_enum)

    # Return data
    return (self._data[pred][part_slice, :].astype(np.float32),
            self._data[_NAME][part_slice],
            )


###
# Internal storage details

_FILE = 'preds{}.npz'
_ALL_PIXEL = 'all_pixel'
_OCCLUDE_TRAINED = 'occlude_trained'
_GRID = 'grid'
_NAME = 'name'
