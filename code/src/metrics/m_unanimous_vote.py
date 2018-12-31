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

MINI_GRID = 3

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
    image_decision = set()


    #Convert threshold to disagreeing values
    if threshold <= 0:
      allowed_disagreeing_values = abs(threshold)
    else:
      allowed_disagreeing_values = size * size * (1 - threshold)


    #Loop through all the windows of predicted labels
    for row in range(len(grid) - size + 1):
      for col in range(len(grid[0]) - size + 1):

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

          image_decision.add(majority_decision)

    return image_decision

  def rolling_score_single_image(self, size, grid, max_threshold=9):
    """
    Calculates the "score" of every prediction.

    The score is the lowest threshold at which the image is predicted
    to be an attack

    Note:
    When we set the threshold highr, more and more images will be output
    as attacks.
    The higher the threhold, the more likely it is that an image will be
    output as an attack

    Inputs:
      size: size of voting window
      grid: numpy array of the argmax labels for one image
    Returns:
      An array of length equal to the number of predictions.
      Each element in the array is equal to the score.
    """
    for threshold in range(0, max_threshold + 1):

      result = self.output_decision(size, grid, -1 * threshold)
      if len(result) > 1:
        return threshold

    return max_threshold + 1

  def get_metric_names(self):
    return ["unanimous_vote"]

  def get_metrics(self):
    metrics = np.empty((self.num_images, 1), dtype=np.float16)
    if DEBUG:
      print('unan vote')

    # For each image
    for image_num in range(self.num_images):
      if DEBUG:
        print('.', end='')

      # Get 2D grid of argmax labels
      grid = np.argmax(self.grid_predictions[image_num], 2)
      if image_num == 0:
        assert grid.ndim == 2, ('grid should be 2D argmax labels', grid.ndim)

      # Score and save metric
      score_0 = self.rolling_score_single_image(MINI_GRID, grid,
                                                MINI_GRID**2)
      metrics[image_num, 0] = score_0

    if DEBUG:
      print()
    return metrics
