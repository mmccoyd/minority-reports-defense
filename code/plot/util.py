## util.py - Functions useful in reporting
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Helper functions for reporting."""

from typing import Tuple

import numpy as np
import numpy.ma as ma

from config import vote_start_end

EPSILON = 1e-10 # use: taking log
STAT = ma.median
STAT_NAME = '_median'

def print_in_grid(vals: np.ndarray, labels: np.ndarray=None,
                  attack_row: int = None, attack_col: int = None,
                  vote_size: int = 3) -> None:
  """Print floats and labels separating out any attack area."""
  # Parse input
  rows, cols = vals.shape
  if labels is None:
    labels = np.array([[' '] * cols for _ in range(rows)])

  # Print in grid
  for row in range(rows):
    if attack_row and row in vote_start_end(attack_row, vote_size):
      print()
    for col in range(cols):
      if attack_col and col in vote_start_end(attack_col, vote_size):
        print('  ', end='')
      print('{lab:s} {val:3.2f}  '.format(lab=labels[row, col],
                                          val=vals[row, col]), end='')
    print()


def softmax2str(softmax: np.ndarray) -> None: # shape (num_labels,)
  def tostr(val):
    return ('{:>8.6f}' if val > 0.01 else '{:>8.0e}').format(val)
  return '  '.join([tostr(val) for val in softmax]) + ' s:' + str(softmax.sum())

def cross_parts2str(cross_array: np.ndarray) -> None: # shape (num_labels,)
  return '  '.join(['{:>8.4f}'.format(val) for val in cross_array])

def cross_and_print(true_dist, unnat_dist) -> None:
  # Clip to avoid zero
  unnat_dist = unnat_dist.clip(EPSILON, 1 - EPSILON)

  # Cross entropy
  cross_parts = -1 * true_dist * np.log(unnat_dist)
  cross = cross_parts.sum()

  print('Cross comps ', cross_parts2str(cross_parts), 'cross:', cross)


def cross_ent_details(soft_max: np.ndarray, # shape (pred_rows, pred_cols, labs)
                      vote_tl: Tuple[int, int], # vote area top left (row, col)
                      vote_size: int, # side length of vote area
                      unobs_soft_max: np.ndarray, # shape (labs,)
                     ) -> None:
  """Print details of why cross entropy is high."""
  # Duplication with main_vote_grid cross_entropy_grid_softmax()

  def obscure_rows(vote_top) -> slice:
    """Rows in a vote area with top left of vote top."""
    return slice(vote_top, vote_top + vote_size)
  def obscure_cols(vote_left) -> slice:
    """Cols in a vote area with top left of vote left."""
    return slice(vote_left, vote_left + vote_size)

  soft_max = soft_max.astype(np.float32)
  unobs_soft_max = unobs_soft_max.astype(np.float32)

  print('Non-obscured image')
  print('Softmax     ', softmax2str(unobs_soft_max))

  vote_softs = soft_max[obscure_rows(vote_tl[0]), obscure_cols(vote_tl[1]), :]
  assert vote_softs.shape == (vote_size, vote_size, soft_max.shape[-1])

  print('Obscured images')
  for row in vote_softs:
    for soft in row:
      print('Softmax     ', softmax2str(soft))
      #cross_and_print(unobs_soft_max, soft)
      #print()
    print()

  # Find STAT of softmax
  obs_stat = STAT(vote_softs, axis=(0, 1))
  obs_stat = obs_stat / obs_stat.sum()
  assert obs_stat.shape == (vote_softs.shape[-1],), obs_stat.shape


  print('Soft', STAT_NAME, softmax2str(obs_stat))

  # Re normalize
  obs_stat = obs_stat / np.sum(obs_stat, keepdims=True)

  # Assign distributions
  true_dist = obs_stat
  unnat_dist = unobs_soft_max

  cross_and_print(unobs_soft_max, obs_stat)
  cross_and_print(obs_stat, unobs_soft_max)
