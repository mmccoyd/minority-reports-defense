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

class MetricBase(object):

# Constructor
  def __init__(self, full_net_predictions: np.array, grid_predictions: np.array, configs={}):
    self.full_predictions = full_net_predictions
    self.grid_predictions = grid_predictions

  @property
  def num_images(self):
    return self.full_predictions.shape[0]

  @property
  def num_features(self):
    return 1

# get_metric_names
  def get_metric_name(self):
    return "Base"

# get_metrics
  def get_metrics(self):
    return np.zeros((self.num_images, 1))

