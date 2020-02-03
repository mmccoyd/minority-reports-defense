## Copyright (C) 2017, Steven Chen <scchen@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
The second highest confidence metric.
"""

import numpy as np

from .base import MetricBase

DEBUG = True

# TODO: Generalize to K greatest softmaxes
class SecondGreatestSoftMaxMetric(MetricBase):
  """
  Return the second greatest softmax value.

  Given the softmax values (for each class) predicted by the all pixel model,
  compute the second greatest softmax value.
  (i.e. the probability of the second most likely class).
  """

  def get_metric_names(self):
    return ["second_greatest_full_softmax"]

  def get_metrics(self):
    if DEBUG:
      print('second greatest')


    # For each row (full softmaxes of each image), finds second greatest value
    metrics = np.apply_along_axis(_get_second_greatest, 1,
                                  self.full_predictions)
    # Reshape into a column vector
    return metrics.reshape((self.num_images, self.num_features))

def _get_second_greatest(arr: np.array):
  # Partitions new copy of array such that arr[-2] is in position, -2.
  return np.partition(arr, -2)[-2]
