## Copyright (C) 2017, 2019 Steven Chen <scchen@berkeley.edu>,
##                     Michael McCoyd <mmccoyd@berkeley.edu>
##                     Won Park <wonpark@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Create vote grid. Feeds into unanimous vote."""

import os
import sys
from collections import defaultdict

import numpy as np

INFO = False
DEBUG = True

class VoteGrid(object):
  """Returns majority vote grid for each window of argmax, if exists.

    Each 3x3 window must be unanimous to vote, based on allowed_dissent."""

  def __init__(self, pred_grid: np.ndarray, size):
    """Save shape of input and size of vote grid.

    Arguments:
    - size: size of voting grid, 3 is the expected
    """
    _num_images, pred_rows, pred_cols, _num_labels = pred_grid.shape
    self.rows, self.cols = pred_rows - (size - 1), pred_cols - (size - 1)
    self.size = size

  def make_grid(self, arg_max_grid: np.ndarray, allowed_dissent: int
               ) -> np.ndarray:
    """Vote grid for one image arg_max_grid and one dissent."""
    required_count = (self.size * self.size) - allowed_dissent
    vote_grid = np.empty((self.rows, self.cols), dtype=np.int8)
    for row in range(self.rows):
      for col in range(self.cols):

        # For window, create dict of votes and their counts
        vote_counts = defaultdict(int)
        for i in range(self.size):  # 2x faster than np.unique, or scipy.mode
          for j in range(self.size):
            pred = arg_max_grid[row + i, col + j]
            vote_counts[pred] += 1
        vote_major = max(vote_counts, key=vote_counts.get)
        count = vote_counts[vote_major]

        #if DEBUG:
        #  print(grid[row:row+size, col:col+size], vote_major, count)

        # Mark window for majority or not voting
        vote_grid[row, col] = (vote_major if count >= required_count else -1)
    return vote_grid

  def make_grid_batch(self, pred_grid: np.ndarray,
                      max_dissent: int = 9) -> np.ndarray:
    """Grid of votes, by window, for each level of dissent, for each image.

    Arguments:
    - pred_grid: numpy array of softmax predictions for all images (i, r, c, l)
    - allowed_dissent: [0..n] of non-unanimous votes allowed in window

    Return:
    - Vote grid with label or -1. (num_imgs, vote_rows, vote_cols, max_dissent).
    """
    # Empty grid for votes
    num_images, _, _, _ = pred_grid.shape
    vote_grid = np.empty((num_images, self.rows, self.cols, max_dissent + 1),
                         dtype=np.int8)

    # For each image
    for image_num in range(num_images):
      #print('\nImage', image_num, file=sys.stderr)

      # Get 2D grid of argmax labels
      arg_max_grid = np.argmax(pred_grid[image_num], 2)

      # For each dissent, get vote grid
      for allowed_dissent in range(0, max_dissent + 1):
        vote_grid[image_num, :, :, allowed_dissent] = (
          self.make_grid(arg_max_grid, allowed_dissent))
    return vote_grid
