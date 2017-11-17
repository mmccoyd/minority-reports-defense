## util.py - Functions useful in reporting
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Helper functions for reporting."""

from typing import Tuple
from io import StringIO

import numpy as np
import numpy.ma as ma

from config import vote_start_end

EPSILON = 1e-10 # use: taking log
STAT = ma.median
STAT_NAME = '_median'

def grid2str(vals: np.ndarray, labels: np.ndarray=None,
             attack_row: int = None, attack_col: int = None,
             vote_size: int = 3) -> str:
  """Lines with floats and labels, separating out any attack area."""
  # Parse input
  rows, cols = vals.shape
  if labels is None:
    labels = np.array([[' '] * cols for _ in range(rows)])

  # Print in grid
  buf = StringIO()
  for row in range(rows):
    if attack_row and row in vote_start_end(attack_row, vote_size):
      buf.write('\n')
    for col in range(cols):
      if attack_col and col in vote_start_end(attack_col, vote_size):
        buf.write('  ')
      buf.write('{lab:s} {val:3.2f}  '.format(lab=labels[row, col],
                                              val=vals[row, col]))
    buf.write('\n')
  return buf.getvalue()


def softmax2str(softmax: np.ndarray) -> None: # shape (num_labels,)
  def tostr(val):
    return ('{:>8.6f}' if val > 0.01 else '{:>8.0e}').format(val)
  return '  '.join([tostr(val) for val in softmax]) + ' s:' + str(softmax.sum())

def cross_parts2str(cross_array: np.ndarray) -> None: # shape (num_labels,)
  return '  '.join(['{:>8.4f}'.format(val) for val in cross_array])

def cross2str(true_dist, unnat_dist) -> str:
  # Clip to avoid zero
  unnat_dist = unnat_dist.clip(EPSILON, 1 - EPSILON)

  # Cross entropy
  cross_parts = -1 * true_dist * np.log(unnat_dist)
  cross = cross_parts.sum()

  return 'Cross comps {} cross: {}'.format(cross_parts2str(cross_parts), cross)


def cross_ent2str(soft_max: np.ndarray, # shape (pred_rows, pred_cols, labs)
                      vote_tl: Tuple[int, int], # vote area top left (row, col)
                      vote_size: int, # side length of vote area
                      unobs_soft_max: np.ndarray, # shape (labs,)
                     ) -> str:
  """String with details of why cross entropy is high."""
  # Duplication with main_vote_grid cross_entropy_grid_softmax()

  def obscure_rows(vote_top) -> slice:
    """Rows in a vote area with top left of vote top."""
    return slice(vote_top, vote_top + vote_size)
  def obscure_cols(vote_left) -> slice:
    """Cols in a vote area with top left of vote left."""
    return slice(vote_left, vote_left + vote_size)

  soft_max = soft_max.astype(np.float32)
  unobs_soft_max = unobs_soft_max.astype(np.float32)

  buf = StringIO()
  buf.write('Non-obscured image\n')
  buf.write('Softmax     {}\n'.format(softmax2str(unobs_soft_max)))

  vote_softs = soft_max[obscure_rows(vote_tl[0]), obscure_cols(vote_tl[1]), :]
  assert vote_softs.shape == (vote_size, vote_size, soft_max.shape[-1])

  buf.write('Obscured images\n')
  for row in vote_softs:
    for soft in row:
      buf.write('Softmax     {}\n'.format(softmax2str(soft)))
      #cross_and_print(unobs_soft_max, soft)
    buf.write('\n')

  # Find STAT of softmax
  obs_stat = STAT(vote_softs, axis=(0, 1))
  obs_stat = obs_stat / obs_stat.sum()
  assert obs_stat.shape == (vote_softs.shape[-1],), obs_stat.shape


  buf.write('Soft {} {}\n'.format(STAT_NAME, softmax2str(obs_stat)))

  # Re normalize
  obs_stat = obs_stat / np.sum(obs_stat, keepdims=True)

  # Assign distributions
  true_dist = obs_stat
  unnat_dist = unobs_soft_max

  buf.write(cross2str(unobs_soft_max, obs_stat) + '\n')
  buf.write(cross2str(obs_stat, unobs_soft_max) + '\n')

  return buf.getvalue()
