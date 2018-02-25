from . import all_metrics
from .util_metrics import metrics_to_dataset
from collections import OrderedDict

import numpy as np

class MetricsFactory():

  def __init__(self):
    self.metrics_datasets = OrderedDict()

  def add(self, dataset_name, full_net_preds, grid_preds, perm, true, is_attack):
    dataset = self.get_metrics_as_dataset(full_net_preds, grid_preds, perm, true, is_attack)
    self.metrics_datasets[dataset_name] = dataset

  def get_datasets(self):
    return self.metrics_datasets


  def get_metrics(self, full_net_preds, grid_preds):
    metrics = []
    metrics_data = []

    for _metric_type, metric_class in all_metrics.METRICS.items():
      metric = metric_class(full_net_preds, grid_preds)
      metric_names = metric.get_metric_names()
      metric_data = metric.get_metrics()
      for i, metric_name in enumerate(metric_names):
        data = metric_data[:, i]
        data = data.reshape(data.shape[0], 1)

        metrics.append(metric_name)
        metrics_data.append(data)

    metrics_data = np.concatenate(metrics_data, axis=1)
    return metrics_data, metrics

  def get_metrics_as_dataset(self, full_net_preds, grid_preds, perm, true, is_attack):
    img_ids = perm.astype(np.int32)
    true_labels = true.astype(np.int32)

    labels_shape = (full_net_preds.shape[0], 1)
    labels = np.ones(labels_shape) if is_attack else np.zeros(labels_shape)

    features, feature_names = self.get_metrics(full_net_preds, grid_preds)

    full_net_misclfs = np.argmax(full_net_preds, axis=1) != true_labels
    full_net_misclfs = full_net_misclfs.reshape((full_net_misclfs.shape[0], 1))

    img_ids = img_ids.reshape(img_ids.shape[0], 1)

    return metrics_to_dataset(features, feature_names, labels, img_ids, full_net_misclfs)
