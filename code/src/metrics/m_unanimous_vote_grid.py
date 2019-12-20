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

class VoteGrid(object):
  """
  Returns metric defined under unanimous_vote.py
  """

  def __init__(self, pred_grid: np.ndarray, size):
    """Get shape of input."""
    _num_images, pred_rows, pred_cols, _num_labels = pred_grid.shape
    self.rows, self.cols = pred_rows - (size - 1), pred_cols - (size - 1)

  #def make_grid(self,

  def make_grid_batch(self, pred_grid: np.ndarray,
                      size: int, max_dissent: int = 9):
    """Grid of votes, by window, for each level of dissent, for each image.

    Each 3x3 window must be unanimous to vote, accounting for allowed_dissent.

    Arguments:
    - size: size of voting grid, 3 is the expected
    - pred_grid: numpy array of softmax predictions for all images (i, r, c, c)
    - allowed_dissent: [0..n] of non-unanimous votes allowed in window

    Return:
    - Vote grid with label or -1. Shape (num_images, vote_rows, vote_cols).
    """
    def grid(arg_max_grid: np.ndarray, required_count: int):
      """Vote grid for one dissent."""
      vote_grid = np.empty((rows, cols), dtype=np.int8)
      for row in range(rows):
        for col in range(cols):
          # For window, create dict of votes and their counts
          vote_counts = defaultdict(int)
          for i in range(size):  # 2x faster than np.unique, or scipy..mode
            for j in range(size):
              pred = arg_max_grid[row + i, col + j]
              vote_counts[pred] += 1
          vote_major = max(vote_counts, key=vote_counts.get)
          count = vote_counts[vote_major]

          #if DEBUG:
          #  print(grid[row:row+size, col:col+size], vote_major, count)

          # Mark window for majority or not voting
          vote_grid[row, col] = (vote_major if count >= required_count else -1)
      return vote_grid

    # Get sizes from inputs
    num_images, pred_rows, pred_cols, _num_labels = pred_grid.shape
    rows, cols = pred_rows - (size - 1), pred_cols - (size - 1)

    # Empty grid for votes
    vote_grid = np.empty((num_images, rows, cols, max_dissent + 1),
                         dtype=np.int8)

    # For each image
    for image_num in range(num_images):
      #print('\nImage', image_num, file=sys.stderr)

      # Get 2D grid of argmax labels
      arg_max_grid = np.argmax(pred_grid[image_num], 2)

      # For each dissent, get vote grid
      for allowed_dissent in range(0, max_dissent + 1):
        required_count = (size * size) - allowed_dissent
        vote_grid[image_num, :, :, allowed_dissent] = grid(arg_max_grid,
                                                           required_count)
    return vote_grid
