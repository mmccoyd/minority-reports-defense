## Copyright (C) 2017-2018, Steven Chen <scchen@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
API for generating metrics from grid predictions to be used as features
for the Forest API to classify attack/validation images.

Example Usage:

add(), get_datasets() are used by Forest

get_metrics() is more a demo used by the main_metrics demo

get_metrics_as_dataset() is used internally.
"""

from collections import OrderedDict
from typing import List, Tuple

import numpy as np

from . import all_metrics
from .util_metrics import metrics_to_dataset

class MetricsFactory():

  def __init__(self):
    self.metrics_datasets = OrderedDict()

  def add(self, dataset_name: str, all_pixel_preds: np.ndarray,
          grid_preds: np.ndarray, perm: np.ndarray, true: np.ndarray,
          is_attack: bool) -> None:
    """
    Adds, converts, and stores outputs of grid (with M models) on a set of
      N images (with K possible classes) into metrics.

    :param dataset_name:
      short name describing where/which experiment the inputted images came from
    :param all_pixel_preds:
      numpy array of (softmax) predictions on the set of images by the full
      unobscured net; shape = (N x K)
    :param grid_preds:
      numpy array of (softmax) predictions on the set of images by the grid;
      shape = (N x K x M)
    :param perm:
      numpy array of the permutation that the grid/model was trained on
      (i.e. the IDs of the N images); shape = (N x 1)
    :param true:
      numpy array of the true labels of the N images; shape = (N x 1)
    :param is_attack:
      whether the inputs are from attack or validation images

    :return: None.
    """
    dataset = self.get_metrics_as_dataset(all_pixel_preds, grid_preds, perm,
                                          true, is_attack)
    self.metrics_datasets[dataset_name] = dataset

  def get_datasets(self) -> OrderedDict:
    """
    :return: dictionary of all datasets that were added to this factory,
             in the form: datasets = {'d1' : dataset1, 'd2' : dataset2...};
    """
    return self.metrics_datasets


  def get_metrics(self, all_pixel_preds: np.ndarray,
                  grid_preds: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    """
    For each metric in the package, generates metric from the inputs,
    and compiles into array of metrics.

    :param all_pixel_preds:
      numpy array of (softmax) predictions on the set of images by the full
      unobscured net
    :param grid_preds:
      numpy array of (softmax) predictions on the set of images by the grid

    :return:
      1) numpy array of the metrics corresponding to the input predictions,
         of shape (N x M),
              where N = total number of images/predictions,
                    M = total number of different metrics
                    (>= number of metric classes in this package)
      2) list of the names of the different metrics in the order they appear
          in the numpy array of metrics
    """
    metrics = []
    metrics_data = []

    # For each existing metric class
    for _metric_type, metric_class in all_metrics.METRICS.items():
      # Create an instance of that metric class with the inputted predictions
      metrics = metric_class(all_pixel_preds, grid_preds)
      metric_names = metrics.get_metric_names()
      metric_data = metrics.get_metrics()

      # Reshape each metric from the metric class into a column vector and
      # concatenate
      for i, metric_name in enumerate(metric_names):
        data = metric_data[:, i]
        data = data.reshape(data.shape[0], 1)

        metrics.append(metric_name)
        metrics_data.append(data)

    metrics_data = np.concatenate(metrics_data, axis=1)
    return metrics_data, metrics

  def get_metrics_as_dataset(self, all_pixel_preds: np.ndarray,
                             grid_preds: np.ndarray, perm: np.ndarray,
                             true: np.ndarray, is_attack: bool):
    """
    Converts outputs of grid (with M models) on a set of N images
    (with K possible classes) into metrics.

    :param all_pixel_preds:
      numpy array of (softmax) predictions on the set of images by the net
      seeing the unobscured all-pixel image ; shape = (N x K)
    :param grid_preds:
      numpy array of (softmax) predictions on the set of images by the grid;
      shape = (N x K x M)
    :param perm:
      numpy array of the permutation that the grid/model was trained on
      (i.e. the IDs of the N images); shape = (N x 1)
    :param true:
      numpy array of the true labels of the N images; shape = (N x 1)
    :param is_attack:
      whether the inputs are from attack or validation images

    :return: None.
    """
    img_ids = perm.astype(np.int32)
    true_labels = true.astype(np.int32)

    labels_shape = (all_pixel_preds.shape[0], 1)
    labels = np.ones(labels_shape) if is_attack else np.zeros(labels_shape)

    features, feature_names = self.get_metrics(all_pixel_preds, grid_preds)

    # Find the images whose full net prediction did not match its true label
    all_pixel_misclfs = np.argmax(all_pixel_preds, axis=1) != true_labels
    print(np.argmax(all_pixel_preds, axis=1).shape)
    print(true_labels.shape)
    all_pixel_misclfs = all_pixel_misclfs.reshape((all_pixel_misclfs.shape[0],
                                                   1))

    img_ids = img_ids.reshape(img_ids.shape[0], 1)

    return metrics_to_dataset(features, feature_names, labels, img_ids,
                              all_pixel_misclfs)
