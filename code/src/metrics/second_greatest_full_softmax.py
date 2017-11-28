## second_greatest_full_softmax.py - measures the second greatest softmax value
## (AKA the second most likely classification) when the full image is evaluated
##
## Copyright (C) 2017, Steven Chen <scchen@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Derives from base to get its nice API.

Constructor given all data from prediction file:
- Full image prediction
- grid of obscured predictions
- config for any needed meta data

etc.


Returns vector(s) of metrics of shape (num_images, num_features_from_metric)
"""
from .base import *

class SecondGreatestSoftMaxMetric(MetricBase):

  def get_metric_name(self):
    return "second_greatest_full_softmax"

  def get_metrics(self):
    # For each row (full softmaxes of each image), finds second greatest value
    metrics = np.apply_along_axis(self.get_second_greatest, 1, self.full_predictions)
    # Reshape into a column vector
    return metrics.reshape((self.num_images, self.num_features))

  def get_second_greatest(self, arr: np.array):
    # Partitions new copy of array such that arr[-2]
    # is in position, -2.
    return np.partition(arr, -2)[-2]




