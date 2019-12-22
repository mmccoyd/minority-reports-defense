## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Store of original, most predicted, and one of low predicted labels.

Creates if given prediction data. Accesses if just given store base.

Use:
  - filtering out incorrectly labeled images.
  - using the one-of-least-predicted as a fixed target for images.

Acts as a store to data and the text file, per rep, it's stored internally.
"""

import gzip
import os.path
import numpy as np
import numpy.ma as ma
import pandas as pd

DEBUG = True

COLS = [ # How stored and returned. Including incorrectly labeled images.
  # id and aLowPred are only crucial cols. Rest we could regenerate.
  # The labeled data.
  'id', 'trueLab', # image id, and original label

  # Whether it is likely correct. If topPred == trueLab.
  'isCorrect',

  # Top prediction
  'topPred', 'topConf',

  # Next most confident prediction. First if several are next
  'nextPred', 'nextConf',

  # Random prediction of those within EPSILON_LEAST of lowest prediction
  # Represents a random choice as a target. Thus not redundant with data_store
  'aLowPred', 'aLowConf',
  'numLow', # number of predictions within EPSILON_LEAST of lowest prediction
]
"""Columns returned to the user. Including incorrectly labeled images."""

class PredTargetStore(object):
  """Record label, isCorrect, most predicted, and a low predicted."""

  def __init__(self, store_base: str) -> np.ndarray:
    """Remember store_base for use by getrep()."""
    self._store_base = store_base
    if DEBUG:
      print('\nTarget Store: ', os.path.realpath(store_base))

  def create_rep(self, ids: np.ndarray, trueLab: np.ndarray,
                 pred_soft: np.ndarray, rep: int) -> None:
    """Save to disk random targets for this repetition of the data."""
    assert not os.path.isfile(self._get_rep_path(rep))
    targets = _most_and_least(ids, trueLab, pred_soft)
    self._save(targets, rep)

  def get_rep(self, rep: int) -> pd.DataFrame:
    """Return prediction and target DataFrame for that repetition."""
    return pd.read_table(self._get_rep_path(rep), sep='\s+', comment='#')

  def _save(self, targets: pd.DataFrame, rep: int):
    """Save data to compressed text file."""
    with gzip.open(self._get_rep_path(rep), mode='wt') as out:
      out.write(_HEADER)
      targets.to_string(out, float_format=lambda x: '%.5f' % x, index=False)

  def _get_rep_path(self, rep: int) -> str:
    """Create rep path to store data."""
    return os.path.join(self._store_base, _TARGETS_FILE.format(rep=rep))

def _most_and_least(ids: np.ndarray,  # (n,)
                    trueLab: np.ndarray,  # (n,)
                    pred_soft: np.ndarray,  # (n, l)
                   ) -> pd.DataFrame:
  """Find a random least likely prediction, also whether original is correct.

  Return: pd.DataFrame with COLS columns.
  """
  def pick_a_low(softmax, limit, rand):
    """Return (a random label under limit, its confidence, num under)."""
    low_indexes, = np.nonzero(softmax < limit)
    numLow = low_indexes.size
    aLowPred = low_indexes[int(rand * numLow)]
    aLowConf = softmax[aLowPred]
    return (aLowPred, aLowConf, numLow)

  # Sanity check inputs
  assert pred_soft.shape[0] == trueLab.size, (pred_soft.shape, trueLab.shape)

  # Id, true label, top prediction
  ret = pd.DataFrame({'id': ids,
                      'trueLab': trueLab,
                      'topPred': np.argmax(pred_soft, axis=1),
                      'topConf': np.amax(pred_soft, axis=1),})
  # isCorrect
  ret['isCorrect'] = np.equal(ret.trueLab, ret.topPred)

  # Second top prediction
  one_hot_top = np.eye(pred_soft.shape[1])[ret.topPred]
  m_pred_soft = ma.masked_array(pred_soft, mask=one_hot_top) # Mask out top
  ret['nextPred'] = m_pred_soft.argmax(axis=1)
  ret['nextConf'] = m_pred_soft.max(axis=1)

  # Random least likely + epsilon prediction, and the number under least + eps.
  rands = np.random.uniform(size=trueLab.size)  # (n,)
  lowestConf = np.amin(pred_soft, axis=1)  # lowest pred confidence (n,)
  low_limit = lowestConf + _EPSILON_LEAST  # cut off for being low (n,)
  low = pd.DataFrame.from_records(
    (pick_a_low(*soft_limit_rand)
     for soft_limit_rand in zip(pred_soft, low_limit, rands)),
    columns=['aLowPred', 'aLowConf', 'numLow'])

  return ret.join(low)[COLS]


######
### Internal details

_EPSILON_LEAST = 1e-3
"""How much difference in confidence we ignore in picking least predicted."""

_TARGETS_FILE = 'targets{rep}.gz'
"""File to store repetition in."""

_HEADER = """\
# Original label, predicted label, a low confidence label selected as the target
# For this repetitions ordering of the images.
#
# Fields are:
# image id, orig label, isCorrect,
# best prediction, best confidence,
# second best prediction, second best confidence,
# a low prediction, its confidence, num preds < lowest + epsilon
#
"""
