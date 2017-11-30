## ones.py - predict ones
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

class OnesMetric(MetricBase):
  """
  Returns a value of 1 for each image.
  """

  def get_metric_names(self):
    return ["ones"]

  def get_metrics(self):
    return np.ones((self.num_images, 1))
