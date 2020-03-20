## Copyright (C) 2017, 2019 Steven Chen <scchen@berkeley.edu>,
##                     Michael McCoyd <mmccoyd@berkeley.edu>
##                     Won Park <wonpark@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Return max minority confidence from prediction grid. Plus vote conf grids."""

import os
import sys
from collections import defaultdict

import numpy as np

INFO = False
DEBUG = True
NUM_LABELS = 10

class VoteGridSoft(object):
  """Return max minortiy confidence, and vote and conf grids that produced it.

  Returns:
  - Vote grid: label voted for by window, shape '[batch, v_rows, v_cols]'
  - Conf grid: Conf of that label, shape '[batch, v_rows, v_cols]'
  - Max Minority conf: Max conf of a minority vote, shape '[batch]'
  """

  def __init__(self, pred_grid: np.ndarray, size: int = 3):
    """Save shape of input and size of vote grid.

    Arguments:
    - size: size of voting grid, 3 is the expected
    """
    _num_images, pred_rows, pred_cols, _num_labels = pred_grid.shape
    self.rows, self.cols = pred_rows - (size - 1), pred_cols - (size - 1)
    self.size = size
    self.window_size = self.size * self.size

  def kern_most_common(self, window: np.ndarray): #-> label grid, 0..1 grid
    """Avg conf of most common in window."""
    # Most common, and their conf     (TODO? do strongest, thogh often same)
    arg_max_grid = np.argmax(window, axis=2)  # 3x3 of highest labels
    most_common = np.bincount(arg_max_grid.flatten()).argmax() # most common
    common_slice = window[:, :, most_common]

    avg_conf = np.sum(common_slice) / self.window_size

    return most_common, avg_conf

  def kern_most_common_exc_one(self, window: np.ndarray): #label grid, 0..1 grid
    """Avg conf of most common in window of softmax predictions."""
    # Most common, and their confidences
    arg_max_grid = np.argmax(window, axis=2)  # 3x3 of highest labels
    most_common = np.bincount(arg_max_grid.flatten()).argmax() # most common
    common_slice = window[:, :, most_common]  # 3x3 slice of label's confs

    # Sum of confs, excluding the lowest
    lowest_conf = common_slice.flatten()[np.argmin(common_slice)]
    sum_conf = np.sum(common_slice)
    sum_less = sum_conf - lowest_conf

    # Avg of confs, excluding the lowest
    avg_conf = sum_less / (self.window_size - 1)

    return most_common, avg_conf

  def make_grid(self, pred_grid: np.ndarray):
    """Grid of majority label and confidence sum, for each window."""
    vote_grid = np.empty((self.rows, self.cols), dtype=np.int8)
    conf_grid = np.empty((self.rows, self.cols), dtype=np.float32)
    for row in range(self.rows):
      for col in range(self.cols):
        window = pred_grid[row:row+self.size, col:col+self.size]
        label, conf = self.kern_most_common_exc_one(window)
        #label, conf = self.kern_most_common(window)
        vote_grid[row, col] = label
        conf_grid[row, col] = conf

    # get highest minority confidence
    labels, counts = np.unique(vote_grid, return_counts=True)
    majority_vote = labels[np.argmax(counts)]
    if len(labels) == 1:
      max_minor_conf = 0
    else:
      minority_confs = conf_grid[vote_grid != majority_vote]
      max_minor_conf = np.amax(minority_confs)

    return vote_grid, conf_grid, majority_vote, max_minor_conf

  def make_grid_batch(self, pred_grid: np.ndarray):
    """Grid of votes, by window, for each image.

    Each 3x3 window votes with the summed confidence of its majority prediction.

    Arguments:
    - pred_grid: numpy array of softmax predictions for all images (i, r, c, l)

    Return:
    - Vote grid with label or -1. Shape (num_images, vote_rows, vote_cols).
    """
    # Empty grid for votes
    num_images, _, _, _ = pred_grid.shape
    vote_grid = np.empty((num_images, self.rows, self.cols), dtype=np.int8)
    conf_grid = np.empty((num_images, self.rows, self.cols), dtype=np.float32)
    majority = np.empty((num_images,), dtype=np.int8)
    max_minority_conf = np.empty((num_images,), dtype=np.float32)

    # Get grid for each image
    for image_num in range(num_images):
      vote, conf, major, max_minor_conf = self.make_grid(
        pred_grid[image_num])
      vote_grid[image_num, :, :] = vote
      conf_grid[image_num, :, :] = conf
      majority[image_num] = major
      max_minority_conf[image_num] = max_minor_conf

    return vote_grid, conf_grid, majority, max_minority_conf
