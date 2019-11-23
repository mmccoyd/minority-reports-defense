## Copyright (C) 2017, 2019 Steven Chen <scchen@berkeley.edu>,
##                     Michael McCoyd <mmccoyd@berkeley.edu>
##                     Won Park <wonpark@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""

"""
import os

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

  def output_decision(self, size, grid, threshold):
    """
    Method that outputs decision.

    Checks to see if there exists any voting grids with majority element
    meeting some threshod.
    Size is determined by input.
    Inputs: size: size of voting grid
            grid: a 2D numpy array of classifications for an image
    Returns: A set of all majority elements found.
    """
    vote_set = set()

    #Convert threshold to disagreeing values
    if threshold <= 0:
      allowed_disagreeing_values = abs(threshold)
    else:
      allowed_disagreeing_values = size * size * (1 - threshold)

    # Empty grid for votes
    rows = len(grid) - size + 1
    cols = len(grid[0]) - size + 1
    vote_grid = np.empty((rows, cols), dtype=np.int8)

    # Loop through all the windows of predicted labels
    for row in range(rows):
      for col in range(cols):

        # Create dict of votes and their counts
        voting_window_results = dict()
        for i in range(size):
          for j in range(size):
            val = grid[row + i][col + j]

            if val not in voting_window_results: # use default dict
              voting_window_results[val] = 0
            voting_window_results[val] += 1

        #Check threshold is met
        majority_decision = max(voting_window_results,
                                key=voting_window_results.get)
        count = voting_window_results[majority_decision]

        if size * size - count <= allowed_disagreeing_values:
          vote_set.add(majority_decision)
          vote_grid[row, col] = majority_decision
        else:
          vote_grid[row, col] = -1

        #print(majority_decision, end=' ')
      #print()

    are_blanks = np.any(np.isin(vote_grid, -1))

    print(f'\nThres: {threshold}, ' +
          f'vote set: {vote_set},  are blanks: {are_blanks}')
    print(f'{vote_grid}')

    return vote_set, are_blanks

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

    for threshold in range(0, -(max_threshold + 1), -1):
      v_set, are_blanks = self.output_decision(size, grid, threshold)
      num_vote_hist.append(len(v_set))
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
