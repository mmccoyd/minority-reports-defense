## base.py - Base class for metrics
##
## Copyright (C) 2017, Steven Chen <scchen@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Base class to create metrics.

Derived classes, in separate files in this dir, create the metrics.
"""
import numpy as np
from typing import List

class MetricBase(object):
  """
  Metric superclass that all metrics inherit from.
  """
  def __init__(self, full_net_predictions: np.array, grid_predictions: np.array, configs={}):
    """
    :param full_net_predictions: softmax predictions for the full net
    :param grid_predictions: softmax predictions for each net of the grid
    :param configs: configures the metrics produced (unused as of now)
    """
    self.full_predictions = full_net_predictions
    self.grid_predictions = grid_predictions

  @property
  def num_images(self):
    """
    :return: Number of images this metric derives metrics for
    """
    return self.full_predictions.shape[0]

  @property
  def num_features(self):
    """
    :return: Number of features returned by this metric
    """
    return 1

  def get_metric_names(self) -> List[str]:
    """
    Returns list human readable names for metrics.
    """
    return ["Base"]

  def get_metrics(self):
    """
    :return: ndarray of metrics with shape (num_images, num_features)
    """
    return np.zeros((self.num_images, 1))
