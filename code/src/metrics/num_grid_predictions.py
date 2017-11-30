## num_grid_predictions.py - predict number of predictions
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

class NumGridPredictionsMetric(MetricBase):
  """
  Given the softmax values predicted by each grid net, finds the class
  predicted by each grid net, and then computes the number of different
  classes predicted on an image by the grid nets.
  """

  def get_metric_names(self):
    return ["num_distinct_grid_predictions"]

  def get_metrics(self):
    grid_class_predictions = np.apply_along_axis(np.argmax, 3, self.grid_predictions)

    grid_pred_shape = self.grid_predictions.shape
    flattened_shape = (grid_pred_shape[0], grid_pred_shape[1] * grid_pred_shape[2])
    flattened_class_predictions = grid_class_predictions.reshape(flattened_shape)

    num_distinct_classes_predicted = np.apply_along_axis(self.count_distinct_classes,
                                                         1, flattened_class_predictions)
    return num_distinct_classes_predicted.reshape((self.num_images, self.num_features))

  def count_distinct_classes(self, classes_vector):
    """
    :param classes_vector: vector of predicted classes
    :return: number of unique classes
    """
    return np.unique(classes_vector).shape[0]
