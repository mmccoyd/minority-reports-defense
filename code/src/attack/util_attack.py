## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Utils for attack images.

Pick target labels for attacks, based on second and least likely.
"""

import os.path
from typing import Tuple
import numpy as np
import numpy.ma as ma

import attack
import model  # for _REPS_DIR, _ALL_PIXEL

TARGET_COLS = [ # Will store, once filter out incorrect images
  # The labeled data, possibly pruned to only those that agree with all_pixel
  ('id', 'u2'),  # image id; redundant, but a check on data being in sync
  ('origLab', 'u1'), # original label; redundant

  # Top prediction by all pixel model
  ('topPred', 'u1'),  # top prediction all_pixel; redundant, but nice
  ('topConf', 'f2'),  # top confidence all_pixel; redundant, but nice

  ('isCorrect', 'b1'), # if origLab agrees with topPred; redundant, but nice

  # Next most confident prediction by all pixel model
  ('nextPred', 'u1'),
  ('nextConf', 'f2'),

  # Random prediction of those within EPSILON_LEAST of lowest prediction
  ('aLowPred', 'u1'),
  ('aLowConf', 'f2'),
  ('numLow', 'u1'), # number of predictions EPSILON_LEAST of lowest prediction
]

EPSILON_LEAST = 1e-3

def parse_file_name(name: str) -> Tuple[int, int, int, int, int]:
  """From attack image file name return: (id, true, row, col, size, target)"""
  match = attack._ATTACK_RE.match(name)
  if not match:
    raise ValueError("File name not expected pattern", name)
  return match.groups()

def find_possible_targets(
    # inputs
    model_soft,  # soft max network
    rep: int,  # experiment of model weights
    cnn_logit,  # the model
    gen_fact,  # source of images
    models_path: str,  # base path of models
  ) -> None:
  """
  Make table of number of least predictions, with random as target.
  """
  # Load weights for full image model
  cnn_logit.load_weights(os.path.join(models_path,
                                      model._REPS_DIR.format(rep=rep),
                                      model._ALL_PIXEL))
  # Get validation predictions
  preds = model_soft.predict_generator(gen_fact.valid(as_tuple=True),
                                       gen_fact.valid_batches)
  # Get true labels
  true_labels = next(gen_fact.valid(
    batch_size=gen_fact.valid_batches * gen_fact.batch_size))[1]

  targets = most_and_least(preds, true_labels)

  print('targets\n', targets[:50])

def most_and_least(
    ids: np.ndarray,
    origLab: np.ndarray,
    pred_soft: np.ndarray,) -> np.ndarray:
  """Find a random least likely prediction, also if original is correct.

  Returns array of TARGET_COLS.
  """
  # Sanity check inputs
  assert pred_soft.shape[0] == origLab.size, (pred_soft.shape, origLab.shape)

  # Define array
  ret = np.zeros(origLab.size, dtype=TARGET_COLS).view(np.recarray)

  # Id and true label
  ret.id = ids
  ret.origLab = origLab

  # Find top prediction, and isCorrect
  ret.topPred = np.argmax(pred_soft, axis=1)
  ret.topConf = np.amax(pred_soft, axis=1)
  ret.isCorrect = np.equal(ret.origLab, ret.topPred)

  # Find second top prediction, by masking out top prediction
  one_hot_top = np.eye(pred_soft.shape[1])[ret.topPred]
  m_pred_soft = ma.masked_array(pred_soft, mask=one_hot_top)
  ret.nextPred = m_pred_soft.argmax(axis=1)
  ret.nextConf = m_pred_soft.max(axis=1)

  # Pick random least likely as target, and find number near lowestConf
  lowestConf = np.amin(pred_soft, axis=1)  # lowest predicted confidence
  rands = np.random.uniform(size=origLab.size)
  for i, (soft, ran, least) in enumerate(zip(pred_soft, rands, lowestConf)):
    least_indexes, = np.nonzero(soft < least + EPSILON_LEAST)
    ret.numLow[i] = least_indexes.size
    target = least_indexes[int(ran * least_indexes.size)]
    ret.aLowPred[i] = target
    ret.aLowConf[i] = soft[target]

  return ret

SAVE_FMT = ('{0.id: >5} {0.origLab}  '
            '{0.isCorrect:d}  '
            '{0.topPred} {0.topConf:7.5f}  '
            '{0.nextPred} {0.nextConf:7.5f}  '
            '{0.aLowPred} {0.aLowConf:7.5f} {0.numLow}\n')
def save(pred_ends: np.ndarray, path: str):
  """Save prediction end points array to file."""
  with open(path, 'w') as out:
    for row in pred_ends:
      out.write(SAVE_FMT.format(row))
