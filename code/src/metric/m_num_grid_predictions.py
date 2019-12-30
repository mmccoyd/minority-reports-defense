## Copyright (C) 2017, Steven Chen <scchen@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
The number of grid predictions metric.
"""

import numpy as np

from .base import MetricBase

DEBUG = True

class NumGridPredictionsMetric(MetricBase):
  """
  Returns the number of highest confidence predictions in the prediction grid.

  Given the softmax values predicted by each grid net, finds the class
  predicted by each grid net, and then computes the number of different
  classes predicted on an image by the grid nets.
  """

  def get_metric_names(self):
    return ["num_distinct_grid_predictions"]

  def get_metrics(self):
    if DEBUG:
      print('numdistinct')

    grid_class_predictions = np.apply_along_axis(
      np.argmax, 3, self.grid_predictions) # shape (images, row, col)


    grid_pred_shape = self.grid_predictions.shape
    flattened_shape = (grid_pred_shape[0],
                       grid_pred_shape[1] * grid_pred_shape[2])
    flattened_class_predictions = (
      grid_class_predictions.reshape(flattened_shape)) #(images, rows * cols)

    num_distinct_classes_predicted = np.apply_along_axis(
      _count_distinct_classes, 1, flattened_class_predictions) #(images, )

    return num_distinct_classes_predicted.reshape(
      (self.num_images, self.num_features))

def _count_distinct_classes(classes_vector):
  """
  Find metric for one image. Helper function to pass to apply.

  :param classes_vector: vector of predicted classes
  :return: number of unique classes
  """
  return np.unique(classes_vector).shape[0]
