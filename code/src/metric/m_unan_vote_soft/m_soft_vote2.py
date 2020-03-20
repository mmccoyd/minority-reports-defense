## Copyright (C) 2017, 2019 Steven Chen <scchen@berkeley.edu>,
##                     Michael McCoyd <mmccoyd@berkeley.edu>
##                     Won Park <wonpark@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Scores vote grid. Feed from separate grid."""

from collections import defaultdict
import os
from typing import Tuple

import numpy as np
import pandas as pd

from config import cfg

MINI_GRID = 3

INFO = False
DEBUG = False

class SoftVoteMetric(object):
  """
  Returns metric defined under unanimous_vote.py
  """
  def set_threshold(self, threshold: float = 0.9):
    """Set cut off for windows to vote."""
    self.threshold = threshold

  def votes_and_non_votes(self, vote_grid, conf_grid) -> Tuple[int, bool]:
    """How many different votes in grid; are there non-vote areas? One image."""

    # Which windows are high enough to count
    high_enough = conf_grid > self.threshold

    # See if multiple votes, get majority
    labels, counts = np.unique(vote_grid[high_enough], return_counts=True)
    if len(labels) > 0:
      majority = labels[np.argmax(counts)]
    else:
      majority = None
    vote_set = set(labels)
    num_different_votes = len(vote_set)

    # See if non-vote areas
    are_non_vote_areas = not np.all(high_enough)

    if DEBUG:
      print(f'Preds:\n{vote_grid}\nConfs:\n{conf_grid}')
      print(f'High enough:\n{high_enough}')
      print(f'Vote set: {vote_set}')
      print(f'Different votes: {num_different_votes}')
      print(f'Non vote areas: {are_non_vote_areas}')

    return num_different_votes, are_non_vote_areas, majority

  def get_rates(self, vote_grid, conf_grid,
                majority_vote, max_minor_conf, val_labels):
    """Turn vote and minority_conf into fp, benign, and cert accuracy rates.

    Arguments:
    - vote_grid: label of most common. Shape (num_images, rows, cols)
    - conf_grid: conf of most common. Shape (num_images, rows, cols)

    Return:
      Array of length equal to the number of predictions.
      Each element in the array is equal to the score.
    """
    # Num images
    num_images, = majority_vote.shape

    # Benign ===
    label_is_right = np.equal(majority_vote, val_labels)
    label_acc_rate = label_is_right.sum() / num_images

    not_alarm = np.less(max_minor_conf, self.threshold)
    fp_rate = 1 - not_alarm.sum() / num_images

    benign_right = np.logical_and(label_is_right, not_alarm)
    benign_acc_rate  = benign_right.sum() / num_images

    # Under Attack
    # Count num voted for at each dissent level, and when no blank
    #counts = np.empty((num_images), dtype=np.uint8)
    #no_blank_at = np.empty((num_images), dtype=np.uint8)

    false_pos = 0
    accurate = 0
    for image_num in range(num_images):
      if DEBUG:
        print(f'\nNum: {image_num}')
      num_different_votes, are_non_vote_areas, majority = (
        self.votes_and_non_votes(vote_grid[image_num], conf_grid[image_num]))

      if num_different_votes > 1:
        false_pos += 1

      if (not are_non_vote_areas) and (num_different_votes == 1):
        if majority == val_labels[image_num]:
          accurate += 1

    fp_rate = false_pos / num_images
    cert_acc_rate = accurate / num_images

    return label_acc_rate, fp_rate, benign_acc_rate, cert_acc_rate
