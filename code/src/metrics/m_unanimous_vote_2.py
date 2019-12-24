## Copyright (C) 2017, 2019 Steven Chen <scchen@berkeley.edu>,
##                     Michael McCoyd <mmccoyd@berkeley.edu>
##                     Won Park <wonpark@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""The new unan vote, reporting if not metric. Feed from separate grid."""

import os
from collections import defaultdict

import numpy as np
import pandas as pd

from .base import MetricBase

MINI_GRID = 3

INFO = False
DEBUG = True

class UnanimousVoteMetric(object):
  """
  Returns metric defined under unanimous_vote.py
  """

  def get_tally(self, vote_grid):
    """Turn grid into tallies by dissent, and when loose blanks.

    Arguments:
    - vote_grid: label or -1, shape (num_images, rows, cols, num_levels)

    Return:
      Array of length equal to the number of predictions.
      Each element in the array is equal to the score.
    """
    # Get sizes
    num_images, vote_rows, vote_cols, num_levels = vote_grid.shape

    # Tally num voted for at each dissent level, and when no blank
    tally = np.empty((num_images, num_levels), dtype=np.uint8)
    no_blank_at = np.empty((num_images), dtype=np.uint8)

    for image_num in range(num_images):
      no_blank_at_found = None  # dissent when no more blank votes
      for dissent in range(0, num_levels):
        grid = vote_grid[image_num, :, :, dissent]

        # Summarize grid
        vote_set = set(np.unique(grid))
        are_blanks = -1 in vote_set
        vote_set.discard(-1)

        # Debug
        print(f'\nDissent: {dissent}, ' +
              f'vote set: {vote_set},  are blanks: {are_blanks}')
        print(f'{vote_set}')
        print(f'{grid}')

        # Record
        tally[image_num, dissent] = len(vote_set)
        if (no_blank_at_found is None) and (not are_blanks):
          no_blank_at_found = dissent

      no_blank_at[image_num] = no_blank_at_found
      print('tally', tally[image_num], 'no_blank_at', no_blank_at[image_num])
    return tally, no_blank_at


  def get_metrics_old(self, tally):
    #hist_path = os.path.join(cfg.model_savedir_lnk, _VOTE_HIST)
    #with open(hist_path, 'w') as f_out:
    #  f_out.write(_VOTE_HIST_HDR)
    #f_out.write(' '.join(str(x) for x in num_vote_hist) +
    #            f' {no_blank_at} \n')

    # Read back file as pandas
    #hist_tab = pd.read_table(hist_path, sep='\s+', comment='#')
    #print(hist_tab)
    #votes = hist_tab[['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']]
    #print()
    #print(votes)
    34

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
