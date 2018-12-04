## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Store of original, most predicted, and one of least predicted labels.

Creates if given prediction data. Accesses if just given store base.

Use:
  - filtering out incorrectly labeled images.
  - using the one-of-least-predicted as a fixed target for images.

Acts as a store to data and the text file, per rep, it's stored in internally.
"""

import gzip
import os.path
import numpy as np
import numpy.ma as ma

TARGET_COLS = [ # How stored and returned. Including incorrectly labeled images.
  # The labeled data. Redundant as in data store but a nice check and convenient
  ('id', 'u2'),  # image id
  ('trueLab', 'u1'), # original label

  # Whether it is likely correct. Redundant as can recompute, but nice
  ('isCorrect', 'b1'), # if trueLab agrees with topPred

  # Top prediction by all pixel model. Redundant as can recompute, but nice
  ('topPred', 'u1'),  # top prediction all_pixel
  ('topConf', 'f2'),  # top confidence all_pixel

  # Next most confident prediction by all pixel model. Redundant, but nice
  ('nextPred', 'u1'),
  ('nextConf', 'f2'),

  # Random prediction of those within EPSILON_LEAST of lowest prediction
  # Represents a random choice as a target. Thus not redundant with data_store
  ('aLowPred', 'u1'),
  ('aLowConf', 'f2'),
  ('numLow', 'u1'), # number of predictions EPSILON_LEAST of lowest prediction
]
"""The columns that are returned to the user."""

class PredTargetStore(object):
  """Record label, isCorrect, most predicted, and a least predicted."""

  def __init__(self, store_base: str) -> np.ndarray:
    """Remember store_base for use by getrep()."""
    self._store_base = store_base

  def create_rep(self, ids: np.ndarray, trueLab: np.ndarray,
                 pred_soft: np.ndarray, rep: int) -> None:
    """Save to disk random targets for this repetition of the data."""
    assert not os.path.isfile(self._get_rep_path(rep))
    pred_ends = _most_and_least(ids, trueLab, pred_soft)
    self._save(pred_ends, rep)

  def get_rep(self, rep: int) -> np.ndarray:
    """Return prediction and target record array for that repetition."""
    array = np.loadtxt(self._get_rep_path(rep), dtype=TARGET_COLS, ndmin=2)
    return array.view(np.recarray)

  def _save(self, pred_ends: np.ndarray, rep: int):
    """Save data to compressed text file."""
    with gzip.open(self._get_rep_path(rep), mode='wt') as out:
      out.write(_HEADER)
      for row in pred_ends:  # numpy savetxt was not working, so do by row
        out.write(_SAVE_FMT.format(row))  # not sure why need [0]

  def _get_rep_path(self, rep: int) -> str:
    """Create rep path to store data."""
    return os.path.join(self._store_base, _PRED_RANGE_FILE.format(rep=rep))

def _most_and_least(ids: np.ndarray,
                    trueLab: np.ndarray,
                    pred_soft: np.ndarray,) -> np.ndarray:
  """Find a random least likely prediction, also whether original is correct.

  Return: array of TARGET_COLS as record array.
  """
  # Sanity check inputs
  assert pred_soft.shape[0] == trueLab.size, (pred_soft.shape, trueLab.shape)

  # Define array
  ret = np.zeros(trueLab.size, dtype=TARGET_COLS).view(np.recarray)

  # Id and true label
  ret.id = ids
  ret.trueLab = trueLab

  # Find top prediction, and isCorrect
  ret.topPred = np.argmax(pred_soft, axis=1)
  ret.topConf = np.amax(pred_soft, axis=1)
  ret.isCorrect = np.equal(ret.trueLab, ret.topPred)

  # Find second top prediction, by masking out top prediction
  one_hot_top = np.eye(pred_soft.shape[1])[ret.topPred]
  m_pred_soft = ma.masked_array(pred_soft, mask=one_hot_top)
  ret.nextPred = m_pred_soft.argmax(axis=1)
  ret.nextConf = m_pred_soft.max(axis=1)

  # Pick random least likely as target, and find number near lowestConf
  lowestConf = np.amin(pred_soft, axis=1)  # lowest predicted confidence
  rands = np.random.uniform(size=trueLab.size)
  for i, (soft, ran, least) in enumerate(zip(pred_soft, rands, lowestConf)):
    least_indexes, = np.nonzero(soft < least + _EPSILON_LEAST)
    ret.numLow[i] = least_indexes.size
    target = least_indexes[int(ran * least_indexes.size)]
    ret.aLowPred[i] = target
    ret.aLowConf[i] = soft[target]

  return ret


######
### Internal details

_EPSILON_LEAST = 1e-3
"""How much difference in confidence we ignore in picking least predicted."""

_PRED_RANGE_FILE = 'targets_predict_range{rep}.gz'
"""File to store repetition in."""

_HEADER = """\
# Original, predictions, and selected target for this repetition of image order
#
# Fields are:
# image id, orig label, isCorrect,
# best prediction, best confidence,
# second best prediction, second best confidence,
# a least prediction, that least confidence, num least predictions
#
#  id  o  c   b b_conf    s s_conf   al al_conf n_l
"""

_SAVE_FMT = ('{0.id: >5} {0.trueLab: >2}  '
             '{0.isCorrect:d}  '
             '{0.topPred: >2} {0.topConf:7.5f}  '
             '{0.nextPred: >2} {0.nextConf:7.5f}  '
             '{0.aLowPred: >2} {0.aLowConf:7.5f} {0.numLow: >2}\n')
"""Format string to create above output."""
