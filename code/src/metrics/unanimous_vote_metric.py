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

  def get_metric_names(self):
    return ["unanimous_vote"]

  def get_metrics(self):
    metrics = np.empty((self.num_images, 1), dtype=np.float16)

    num_predictions = len(self.grid_predictions)

    for image_num in range(num_predictions):
      image = predictions[image_num]
      image = np.argmax(image, 2)
       
      score_0 = mm.rolling_score_single_image(3, image, 0)
      metrics[image_num,0] = score_0

    return metrics
