## Copyright (C) 2017, 2019 Steven Chen <scchen@berkeley.edu>,
##                     Michael McCoyd <mmccoyd@berkeley.edu>
##                     Won Park <wonpark@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""

"""
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from .base import MetricBase

MINI_GRID = 3

INFO = False
DEBUG = True

class UnanimousVoteMetric(MetricBase):
  """
  Returns metric defined under unanimous_vote.py
  """

  def vote_set(self, size: int, grid: np.ndarray, allowed_dissent: int):
    """
    Set of window votes, for allowed_dissent. If non-votes remain. Vote grid.

    Each 3x3 window must be unanimous to vote, accounting for allowed_dissent.

    Arguments:
    - size: size of voting grid, 3 is the expected
    - grid: a 2D numpy array of classifications for an image
    - allowed_dissent: [0..n] of non-unanimous votes allowed in window

    Return:
    - Set of all majority elements found, if non-votes remain, vote_grid
    """
    # Empty grid for votes. Required count.
    rows, cols = np.subtract(grid.shape, (size - 1))
    vote_grid = np.empty((rows, cols), dtype=np.int8)
    required_count = (size * size) - allowed_dissent

    # Get vote for each window
    for row in range(rows):
      for col in range(cols):
        # For window, create dict of votes and their counts
        vote_counts = defaultdict(int)
        for i in range(size):  # 2x faster than np.unique, or scipy..mode
          for j in range(size):
            vote_counts[grid[row + i][col + j]] += 1
        vote_major = max(vote_counts, key=vote_counts.get)
        count = vote_counts[vote_major]

        #if DEBUG:
        #  print(grid[row:row+size, col:col+size], vote_major, count)

        # Mark window for majority or not voting
        vote_grid[row, col] = vote_major if count >= required_count else -1

    # Summarize grid
    votes, counts = np.unique(vote_grid, return_counts=True)
    vote_set = set(votes)
    are_blanks = -1 in vote_set
    vote_set.discard(-1)

    return vote_set, are_blanks, vote_grid

  def rolling_score_single_image(self, size, grid, max_threshold=9):
    """Score of image prediction grid is threashold at which it is an attack.

    The score is the lowest threshold at which the image is predicted
    to be an attack

    A higher threhold means more images are seen as attacks.

    Input:
    - size: size of voting window
    - grid: numpy array of the argmax labels for one image

    Return:
      Array of length equal to the number of predictions.
      Each element in the array is equal to the score.
    """
    num_vote_hist = []
    no_blank_at = None

    for threshold in range(0, max_threshold + 1):
      vote_set, are_blanks, vote_grid = self.vote_set(size, grid, threshold)
      print(f'\nThres: {threshold}, ' +
            f'vote set: {vote_set},  are blanks: {are_blanks}')
      print(f'{vote_set}')
      print(f'{vote_grid}')

      num_vote_hist.append(len(vote_set))
      if (no_blank_at is None) and (not are_blanks):
        no_blank_at = - threshold

    return num_vote_hist, no_blank_at


  def get_metric_names(self):
    return ["unanimous_vote"]

  def get_metrics(self, cfg):
    hist_path = os.path.join(cfg.model_savedir_lnk, _VOTE_HIST)

    with open(hist_path, 'w') as f_out:
      f_out.write(_VOTE_HIST_HDR)

      metrics = np.empty((self.num_images, 1), dtype=np.float16)
      total_vul = 0

      # For each image
      for image_num in range(self.num_images):
        print('\nImage', image_num)

        # Get 2D grid of argmax labels
        grid = np.argmax(self.grid_predictions[image_num], 2)

        num_vote_hist, no_blank_at = self.rolling_score_single_image(
          MINI_GRID, grid, MINI_GRID**2)

        print('vote hist:', num_vote_hist, 'no blank at:', no_blank_at, '\n\n')
        f_out.write(' '.join(str(x) for x in num_vote_hist) +
                    f' {no_blank_at} \n')
    # hist file gets closed


    print('num images', self.num_images)

    # Read back file as pandas
    hist_tab = pd.read_table(hist_path, sep='\s+', comment='#')
    print(hist_tab)
    votes = hist_tab[['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']]
    #print()
    #print(votes)

    # Extra votes by threashold
    extra_votes = votes - 1
    #print('Extra votes\n', extra_votes)


    # False pos by threshold  (how many have more than one vote)
    more_votes = extra_votes > 0
    #print('more votes\n', more_votes)
    more_votes_sum = more_votes.sum()
    print('more votes sum\n', more_votes_sum.to_frame().T)
    false_pos = more_votes_sum / self.num_images
    print('False pos\n', false_pos * 100)


    # Vulnerable rate ( 9 * num vul)
    no_vul_start = hist_tab['blank'].to_numpy()
    #print('vul start', no_vul_start)

    idx = np.arange(10)
    #print('a range', idx)
    vul_at = np.zeros((self.num_images, 10), dtype=np.int8)
    for i in range(self.num_images):
      vals = (idx < no_vul_start[i]).astype(np.int8)
      vul_at[i, :] = vals

    vul_at = pd.DataFrame(vul_at)
    if INFO:
      print('blanks at\n', vul_at)
    vul_at_sum = vul_at.sum()
    print('blanks sum\n', vul_at_sum.to_frame().T)
    vul_rate = vul_at_sum / self.num_images
    print('vul images rate\n', vul_rate * 100)

    # Combine
    if False:
      to_print = pd.DataFrame({'fp': false_pos, 'vul': vul_rate})

      to_print = false_pos.to_frame()
      print(to_print)
      #to_print = to_print.join(vul_rate)
      print(pd.concat([false_pos, vul_rate], axis=0))





_VOTE_HIST = 'vote_hist.txt'
_VOTE_HIST_HDR = "0 1 2 3 4 5 6 7 8 9 blank\n"
