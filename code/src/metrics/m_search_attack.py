## Copyright (C) 2017, Steven Chen <scchen@berkeley.edu>,
##                     Michael McCoyd <mmccoyd@berkeley.edu>
##                     Won Park <wonpark@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""

"""

import numpy as np

from .base import MetricBase

DEBUG = True
CODE_NO_ATTACK = "No Attack"
CODE_MULITPLE = "Multiple Modes"
CODE_ATTACK = "Under Attack"

class SearchAttackMetric(MetricBase):
  """
  Returns metric defined under search_attack.py
  """

  def search_for_attack(self, size, grid, threshold_attack,
                        threshold_decision):
    """
    Search for attack given 3D grid of one image's label softmax predictions.

    Inputs: size: size of voting window
      grid: 2D numpy array of argmax labels
      threshold_decision: threshold for how many votes should be in a window
      threshold_attack: threshold for how many votes in grid can not be mode
    Returns: result of votes, return code
    """
    grid_decision = set()

    num_decisions = grid.shape[0] * grid.shape[1]

    # Threshold attacks gets <= num_decisions (441), as a -arg or as a ratio arg
    if threshold_attack <= 0:  # use as subtract from all
      threshold_attack = num_decisions + threshold_attack
    else:  # use as ratio of all
      threshold_attack = int(num_decisions * threshold_attack)

    # Threshold decisions gets <= size * size (9), as a -arg or as a ratio arg
    if threshold_decision <= 0:  # use as subtract from all
      threshold_decision = size * size + threshold_decision
    else:  # use as a ratio of all
      threshold_decision = int(threshold_decision * size * size)

    # Get label:count dict and max occurance
    count_dictionary = dict(zip(*np.unique(grid, return_counts=True)))
    max_occurence = max(count_dictionary.values())

    # There may be more than one most frequent, get them
    most_frequent_labels = [x for x in count_dictionary.keys() \
                               if count_dictionary[x] == max_occurence]

    # If more than one most frequent, return a sort of error
    if len(most_frequent_labels) > 1:
      return most_frequent_labels, CODE_MULITPLE  # sort of an error code

    # If most frequent is >= to, now lower, threshold, return NO_ATTACK
    if max_occurence >= threshold_attack:
      return most_frequent_labels[0], CODE_NO_ATTACK

    # We must be under attack, and assume mode is the adversary
    grid_decision = set()
    # Slide the voting window along, looking for a unanimous window, over patch
    # If we find only one, it is likely the patch and the correct label
    for row in range(len(grid) - size + 1):
      for col in range(len(grid[0]) - size + 1):

        # Dict of label:count in window
        voting_window_results = dict(zip(*np.unique(
          grid[row:row+size, col:col+size], return_counts=True)))

        # Check threshold is met
        majority_decision = max(voting_window_results,
                                key=voting_window_results.get)
        count = voting_window_results[majority_decision]

        if (count >= threshold_decision and
            majority_decision != most_frequent_labels[0]):

          grid_decision.add(majority_decision)

    return grid_decision, CODE_ATTACK


  def rolling_score_single_image(self, size, grid, threshold_decision,
                                 max_threshold=100):
    """
    Calculates the "score" of one image's prediction grid

    The score is the lowest attack_threshold at which the grid is
    predicted to be not an attack

    Note: Low attack_thresholds = grid more likely to be flagged as attack

    Inputs:
      size: size of voting window
      grid: 2D numpy array of argmax labels
      threshold_decision: threshold for how many votes should be in a window
      threshold_attack: threshold for how many votes in grid can not be mode
    Returns:
      An array of length equal to the number of predictions.
      Each element in the array is equal to the score.
    """
    # Find lowest threshold for which output is "No Attack"
    for threshold in range(0, max_threshold):
      _result, return_code = self.search_for_attack(size, grid, -1 * threshold,
                                                    threshold_decision)
      if return_code == CODE_NO_ATTACK:
        return threshold

    return max_threshold


  def get_metric_names(self):
    return ["search_attack_size3"]

  def get_metrics(self):
    if DEBUG:
      print('Search')

    metrics = np.empty((self.num_images, 1), dtype=np.float16)

    # For each image
    for image_num in range(self.num_images):
      if DEBUG:
        print('.', end='', flush=True)

      # Get 2D grid of argmax labels
      grid = np.argmax(self.grid_predictions[image_num], 2)

      # Score and save metric
      score_0 = self.rolling_score_single_image(3, grid, 0)
      metrics[image_num, 0] = score_0

    if DEBUG:
      print()
    return metrics
