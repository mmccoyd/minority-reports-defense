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
import main_metrics as mm

class UnanimousVoteMetric(MetricBase):
  """
  Returns metric defined under unanimous_vote.py
  """

  def output_decision(self, size, image, threshold):
    """
    Method that outputs decision.
    Checks to see if there exists any voting grids with majority element meeting some threshod.
    Size is determined by input.  
    Inputs: size: size of voting grid
            image: a 2D numpy array of classifications for an image
    Returns: A set of all majority elements found. 
    """
    image_decision = set()


    #Convert threshold to disagreeing values
    if threshold <= 0:
        disagreeing_values = abs(threshold)
    else:
        disagreeing_values = size * size * (1 - threshold)
    

    #Loop through all the pixels
    for x in range(len(image) - size + 1):
        for y in range(len(image[0]) - size + 1):
            
        
            voting_window_results= dict()

            for i in range(size):
                for j in range(size):
                    val = image[x + i][y + j]

                    if val not in voting_window_results:
                        voting_window_results[val] = 0
                    voting_window_results[val] += 1

            #Check threshold is met
            majority_decision = max(voting_window_results, key=voting_window_results.get)
            count = voting_window_results[majority_decision]

            if size * size - count <= disagreeing_values:

                image_decision.add(majority_decision)

    return image_decision

  def rolling_score_single_image(self, size, image, max_threshold = 9):
    """
    Calculates the "score" of every prediction.
    The score is the lowest threshold at which the image is predicted to be an attack

    Note: 
    The higher the threhold, the more likely it is that an image will be outputted as an attack

    Inputs: 
      size: size of voting window
      image: numpy array of single image prediction
    Returns: 
      An array of length equal to the number of predictions.
      Each element in the array is equal to the score. 
    """

    
    for threshold in range(0, max_threshold + 1):
      
      result = self.output_decision(size, image, -1 * threshold)
      if len(result) > 1: 
        return threshold

    return max_threshold + 1

  def get_metric_names(self):
    return ["unanimous_vote"]

  def get_metrics(self):
    metrics = np.empty((self.num_images, 1), dtype=np.float16)

    num_predictions = len(self.grid_predictions)

    for image_num in range(num_predictions):
      image = predictions[image_num]
      image = np.argmax(image, 2)
       
      score_0 = self.rolling_score_single_image(3, image, 0)
      metrics[image_num,0] = score_0

    return metrics
