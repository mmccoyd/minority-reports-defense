## Copyright (C) 2017, 2019 Steven Chen <scchen@berkeley.edu>,
##                     Michael McCoyd <mmccoyd@berkeley.edu>
##                     Won Park <wonpark@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Create vote grid. Not really a metric. Need to move."""

import os
import sys
from collections import defaultdict

import numpy as np

INFO = False
DEBUG = True

class VoteGridSoft(object):
  """ Returns sum of confidences for majority prediction. """

  def __init__(self, pred_grid: np.ndarray, size):
    """Save shape of input and size of vote grid.

    Arguments:
    - size: size of voting grid, 3 is the expected
    """
    _num_images, pred_rows, pred_cols, _num_labels = pred_grid.shape
    self.rows, self.cols = pred_rows - (size - 1), pred_cols - (size - 1)
    self.size = size

  def make_grid(self, pred_grid: np.ndarray):
    """Grid of confidence sums, of majority prediction, for each window."""
    vote_grid = np.empty((self.rows, self.cols), dtype=np.int8)
    for row in range(self.rows):
      for col in range(self.cols):

        window = pred_grid[row:row+self.size, col:col+self.size]
        #print('win shape', window.shape, file=sys.stderr)
        print('')

        top_preds = np.argmax(window, axis=2)
        most_common = np.bincount(top_preds.flatten()).argmax()
        print(f'top preds\n{top_preds} {most_common}')

        common_is_max = top_preds == most_common
        print(f'common is max\n{common_is_max}')

        common_slice = window[:, :, most_common]

        conf_if_top = common_slice[common_is_max]
        sum = np.sum(conf_if_top)
        print(f'conf of globol common\n{common_slice}, if top: {conf_if_top}'
              f', sum: {sum}')

        #if DEBUG:
        #  print(grid[row:row+size, col:col+size], vote_major, count)

        # Mark window for majority or not voting
        vote_grid[row, col] =  sum
    print('grid', vote_grid)
    return vote_grid

  def make_grid_batch(self, pred_grid: np.ndarray):
    """Grid of votes, by window, for each level of dissent, for each image.

    Each 3x3 window must be unanimous to vote, accounting for allowed_dissent.

    Arguments:
    - pred_grid: numpy array of softmax predictions for all images (i, r, c, c)
    - allowed_dissent: [0..n] of non-unanimous votes allowed in window

    Return:
    - Vote grid with label or -1. Shape (num_images, vote_rows, vote_cols).
    """
    # Empty grid for votes
    num_images, _, _, _ = pred_grid.shape
    vote_grid = np.empty((num_images, self.rows, self.cols), dtype=np.float32)

    # Get grid for each image
    for image_num in [0]: #range(num_images):
      #print('\nImage', image_num, file=sys.stderr)
      vote_grid[image_num, :, :] = self.make_grid(pred_grid[image_num])
    return vote_grid
