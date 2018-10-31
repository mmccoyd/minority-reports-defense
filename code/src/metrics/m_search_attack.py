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
    Method that searches for an attack given 3D numpy array of image.

    Inputs: size: size of voting window
      grid: 3D numpy array of image label softmax predictions
      threshold_decision: threshold for how many votes should be in a window
      threshold_attack: threshold for how many votes in grid can not be mode
    Returns: result of votes, return code
    """

    grid_decision = set()

    num_decisions = grid.shape[0] * grid.shape[1]

    if threshold_attack <= 0:
      threshold_attack = num_decisions + threshold_attack
    else:
      threshold_attack = int(num_decisions * threshold_attack)


    if threshold_decision <= 0:
      threshold_decision = size * size + threshold_decision
    else:
      threshold_decision = int(threshold_decision * size * size)

    #Determine the counts of the decisions for the image:
    unique_values, positions = np.unique(image, return_inverse=True)
    counts = np.bincount(positions)

    count_dictionary = dict(zip(unique_values, counts))
    max_occurence = max(counts)

    most_frequent_decisions = [x for x in count_dictionary.keys() \
                                if count_dictionary[x] == max_occurence]


    if len(most_frequent_decisions) > 1:
      return most_frequent_decisions, CODE_MULITPLE

    if len(most_frequent_decisions) == 1 and max_occurence >= threshold_attack:
      return most_frequent_decisions[0], CODE_NO_ATTACK

    #We must be under attack.

    grid_decision = set()
    #Slide the voting window along
    for x in range(len(grid) - size + 1):
      for y in range(len(grid[0]) - size + 1):

        voting_window_results = dict()

        #Iterate through the voting window
        for i in range(size):
          for j in range(size):
            val = grid[x + i][y + j]

            if val not in voting_window_results:
              voting_window_results[val] = 0
            voting_window_results[val] += 1

        #Check threshold is met
        majority_decision = max(voting_window_results,
                                key=voting_window_results.get)
        count = voting_window_results[majority_decision]

        if (count >= threshold_decision and
            majority_decision != most_frequent_decisions[0]):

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
    #Check for lowest threshold value in which output is "No Attack"
    for threshold in range(0, max_threshold):
      _result, return_code = self.search_for_attack(size, grid, -1 * threshold,
                                                    threshold_decision)
      if return_code == CODE_NO_ATTACK:
        return threshold

    return max_threshold


  def get_metric_names(self):
    return ["search_attack_size3"]

  def get_metrics(self):
    # Check grid preds is softmaxes
    assert self.grid_predictions.ndim == 4, (
      'grid_preds should be 4D array of all images label softmax',
      self.grid_predictions.shape)

    metrics = np.empty((self.num_images, 1), dtype=np.float16)

    # For each image
    for image_num in range(self.num_images):
      # Get 2D grid of argmax labels
      grid = np.argmax(self.grid_predictions[image_num], 2)
      if image_num == 0:
        assert grid.ndim == 2, ('grid should be 2D argmax labels', grid.ndim)

      # Score and save metric
      score_0 = self.rolling_score_single_image(3, grid, 0)
      metrics[image_num, 0] = score_0

    return metrics
