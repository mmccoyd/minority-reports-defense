## Copyright (C) 2017, Steven Chen <scchen@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Utilities for compiling and preprocessing metric data to feed into random
forest classifier.
"""

from typing import Tuple
import numpy as np

def dataset_to_random_forest_inputs(dataset) -> Tuple[np.ndarray, np.ndarray]:
  """
  :param dataset: record array to convert into ndarrays for random forest input
  :return: tuple of data and labels for dataset as ndarray
  """
  # Convert record array to ndarray
  dataset_as_arr = dataset.view(np.float64)

  # Split into last column (labels) and remaining columns (data)
  data, labels = dataset_as_arr[:, :-1], dataset_as_arr[:, -1]

  return data, labels

def build_datasets(attack_files, validation_files
                  ) -> Tuple[np.recarray, np.recarray, Tuple[str]]:
  """
  Convert list of attack/validate image metric files to training/test datasets.

  Used to feed into a classifier to distinguish attack and validation images.
  :param attack_files: list of files with attack image metrics
  :param validation_files: list of files with validation image metrics
  :return: a tuple of the training and test datasets as record arrays
  """
  # 1) Iterate through attack/validation files, build features, concatenate
  attack_dataset, validation_dataset, feature_names = build_features(
    attack_files, validation_files)

  # 2) Partition 90% of attack and validation for training, 10% for testing
  attack_num_test = attack_dataset.shape[0] // 10
  attack_training_dataset = attack_dataset[:-attack_num_test]
  attack_test_dataset = attack_dataset[-attack_num_test:]

  val_num_test = validation_dataset.shape[0] // 10
  val_training_dataset = validation_dataset[:-val_num_test]
  val_test_dataset = validation_dataset[-val_num_test:]

  # 3) Merge 90% of attack with 90% of validation, same for 10%
  training_dataset = np.concatenate(
    (attack_training_dataset, val_training_dataset))
  test_dataset = np.concatenate((attack_test_dataset, val_test_dataset))

  return training_dataset, test_dataset, feature_names

def build_features(attack_files, validation_files
                  ) -> Tuple[np.recarray, np.recarray, Tuple[str]]:
  """
  Compile attack and validation metric files into a single array.

  Also validates that given metric files all have the same set of features.
  """
  attack_dataset, attack_features = _build_features(attack_files,
                                                    is_attack=True)
  validation_dataset, validation_features = _build_features(validation_files,
                                                            is_attack=False)

  assert attack_features == validation_features
  feature_names = attack_features

  return attack_dataset, validation_dataset, feature_names

def _build_features(metrics_files, is_attack=False
                   ) -> Tuple[np.recarray, Tuple[str]]:
  """
  Compiles metric files into single record array and validate.

  Check all files have same features.
  """
  all_features = []
  features = build_features_from_file(metrics_files[0], is_attack=is_attack)

  all_features.append(features)
  feature_names = features.dtype.names

  for i in range(1, len(metrics_files)):
    metrics_file = metrics_files[i]
    features = build_features_from_file(metrics_file, is_attack=is_attack)

    if feature_names != features.names:
      #TODO: throw error, all feature names should match
      print(metrics_file, "ignored--different metric features")
      continue

    all_features.append(features)
    feature_names = features.dtype.names

  return np.concatenate(all_features), feature_names



def build_features_from_file(metrics_file: str, is_attack=False) -> np.recarray:
  """
  Reads metric data from file and converts to a record array
  """
  # pylint: disable=too-many-locals

  raw_input_metrics = np.load(metrics_file)

  feature_names = []
  raw_features = []

  for metric_name in sorted(list(raw_input_metrics.keys())):
    metric = raw_input_metrics[metric_name]

    raw_features.append(metric)
    num_features_in_metric = metric.shape[1]
    if num_features_in_metric <= 1:
      feature_names.append(metric_name)
    else:
      feature_names.extend(
        ["{}_{}".format(metric_name, i) for i in range(num_features_in_metric)])

  features = np.concatenate(raw_features, axis=1)
  num_images, num_features = features.shape

  labels_shape = (num_images, 1)
  labels = np.ones(labels_shape) if is_attack else np.zeros(labels_shape)

  metrics_dataset_as_array = np.concatenate([features, labels], axis=1)
  feature_names.append("Label")

  feature_formats = [np.float64 for _ in range(num_features + 1)]
  datatype = dict(names=feature_names, formats=feature_formats)

  metrics_dataset = metrics_dataset_as_array.view(dtype=datatype,
                                                  type=np.recarray)

  return metrics_dataset
