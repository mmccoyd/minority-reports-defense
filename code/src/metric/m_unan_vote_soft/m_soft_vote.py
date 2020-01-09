## Copyright (C) 2017, 2019 Steven Chen <scchen@berkeley.edu>,
##                     Michael McCoyd <mmccoyd@berkeley.edu>
##                     Won Park <wonpark@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Scores vote grid. Feed from separate grid."""

import os
from collections import defaultdict

import numpy as np
import pandas as pd

from config import cfg

MINI_GRID = 3

MIN_AVG_CONF = .95

INFO = False
DEBUG = True

class SoftVoteMetric(object):
  """
  Returns metric defined under unanimous_vote.py
  """

  def get_counts(self, vote_grid, conf_grid):
    """Turn grid into ....

    Arguments:
    - vote_grid: label of most common. Shape (num_images, rows, cols)
    - conf_grid: conf of most common. Shape (num_images, rows, cols)

    Return:
      Array of length equal to the number of predictions.
      Each element in the array is equal to the score.
    """
    # Get sizes
    num_images, vote_rows, vote_cols = vote_grid.shape

    conf_grid /= 9

    # Count num voted for at each dissent level, and when no blank
    #counts = np.empty((num_images), dtype=np.uint8)
    #no_blank_at = np.empty((num_images), dtype=np.uint8)

    false_pos = 0
    vul_images = 0
    for image_num in range(num_images):
      preds = vote_grid[image_num, :, :]
      confs = conf_grid[image_num, :, :]
      print(f'\nNum: {image_num}')
      print(f'Preds:\n{preds}')
      print(f'Confs:\n{confs}')

      # Bool array of high enough to count
      high_enough = confs > cfg.lower_soft_avg_threshold
      print(f'High enough:\n{high_enough}')
      if not np.all(high_enough):
        print('Vulnerable')
        vul_images += 1


      # Summarize grid
      vote_set = set(np.unique(preds[high_enough]))
      print(f'Vote set: {vote_set}')

      if len(vote_set) > 1:
        false_pos += 1

      # Record
      #counts[image_num, dissent] = len(vote_set)
      #if (no_blank_at_found is None) and (not are_blanks):
      #  no_blank_at_found = dissent

      #no_blank_at[image_num] = no_blank_at_found
      #print('counts', counts[image_num], 'no_blank_at', no_blank_at[image_num])
    #return counts, no_blank_at

    fp_rate = false_pos / num_images
    vul_rate = vul_images / num_images
    print(f'False Pos rate: {fp_rate * 100}%  fp:{false_pos} imgs:{num_images}')
    print(f'Vul images rate: {vul_rate * 100}% fp:{vul_images}')


  def get_rates(self, votes: np.ndarray, no_blank_at: np.ndarray):
    """Compute false positive rate and vulnerable rate.

    Arguments:
    - votes: number of votes or -1 for each dissent. shape (num_img, dissents
    - no_blank_at: first dissent that has not blanks. shape (num_img)
    """
    num_images, max_dissent = votes.shape

    #### False Pos

    # If extra votes
    extra_votes = votes > 1
    print('If extra votes\n', extra_votes)

    extra_votes_sum = extra_votes.sum(axis=0)
    print('If extra votes sum\n', extra_votes_sum)#.to_frame().T)

    # False pos by threshold  (how many have extra votes)
    false_pos = extra_votes_sum / num_images
    print('False pos\n', false_pos * 100)
    print('\n\n')

    #### Vulnerable
    # Extra votes by threashold
    num_extra_votes = votes - 1
    print('Extra votes\n', extra_votes)

    vulnerable = np.zeros(votes.shape, np.uint)
    for image_num in range(num_images):
      for dissent in range(max_dissent):
        if dissent < no_blank_at[image_num]:
          vulnerable[image_num, dissent] = 9
        elif extra_votes[image_num, dissent]:
          vulnerable[image_num, dissent] = num_extra_votes[image_num, dissent]

    print(f'Vulnerable \n{vulnerable}')

    vul_rate = vulnerable / 9
    print(f'Vulrates \n{vul_rate}')

    vul_avg = np.average(vul_rate, axis=0)
    print(f'Vul average \n{vul_avg}')

    rates = pd.DataFrame({'falsepos': false_pos * 100,
                          'vul': vul_avg * 100})
    print(rates)


_VOTE_HIST = 'certified_vote_hist.txt'
_VOTE_HIST_HDR = "0 1 2 3 4 5 6 7 8 9 blank\n"
