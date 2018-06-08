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
import re

IMG_ID_KEY = 'Id'
MISCLF_KEY = 'Misclassified'

def dataset_to_random_forest_inputs(dataset) -> Tuple[np.ndarray, np.ndarray]:
  """
  :param dataset: record array to convert into ndarrays for random forest input
  :return: tuple of data and labels for dataset as ndarray
  """
  # Convert record array to ndarray
  print("Dataset", dataset.dtype)
  ids = dataset[IMG_ID_KEY]
  print("IMAGE IDS", ids.dtype)
  misclfs = dataset[MISCLF_KEY]
  all_cols_but_ids = list(dataset.dtype.names)[:-2]
  dataset_as_arr = dataset[all_cols_but_ids].view(np.float64)

  # Split into last column (labels) and remaining columns (data)
  data, labels = dataset_as_arr[:, :-1], dataset_as_arr[:, -1]

  return data, labels, ids, misclfs

def build_datasets(attack_dataset, validation_dataset, for_training=True
                                ) -> Tuple[np.recarray, np.recarray]:
  """
  Convert list of attack/validate image metric files to training/test datasets for training.

  Used to feed into a classifier to distinguish attack and validation images.
  :param attack_files: list of files with attack image metrics
  :param validation_files: list of files with validation image metrics
  :return: a tuple of the training and test datasets as record arrays
  """

  if for_training:
    # 1) Partition 90% of attack and validation for training, 10% for testing
    attack_num_test = attack_dataset.shape[0] // 10
    attack_training_dataset = attack_dataset[:-attack_num_test]
    attack_test_dataset = attack_dataset[-attack_num_test:]

    val_num_test = validation_dataset.shape[0] // 10
    val_training_dataset = validation_dataset[:-val_num_test]
    val_test_dataset = validation_dataset[-val_num_test:]

    # 2) Merge 90% of attack with 90% of validation, same for 10%
    training_dataset = np.concatenate(
      (attack_training_dataset, val_training_dataset))
    test_dataset = np.concatenate((attack_test_dataset, val_test_dataset))
  else:
    training_dataset = np.zeros((0, 0)) # Nothing in training dataset
    test_dataset = np.concatenate((attack_dataset, validation_dataset))

  return training_dataset, test_dataset

def compile_datasets(datasets, for_training=True, prop_training=0.9):
  """
  Convert list of attack/validation image metrics into training/test datasets for training.
  :param datasets: list of datasets (numpy arrays from metrics_to_dataset()) to compile
  :param for_training: Optional. whether the datasets should be split into training/test after compilation. If false, then the training dataset is empty.
  :param prop_training:  Optional. proportion of total images from the datasets to reserve for training.
  :return: training and test datasets to use as input features to the Forest class for training
  """

  if for_training:
    training_sets, test_sets = [], []
    for dataset in datasets:
      print(type(dataset))
      num_training = int(np.round(dataset.shape[0] * prop_training))
      print(num_training)
      training_set = dataset[:num_training,:]
      test_set = dataset[num_training:,:]

      training_sets.append(training_set)
      test_sets.append(test_set)

    training_dataset = np.concatenate(tuple(training_sets))
    test_dataset = np.concatenate(tuple(test_sets))

  else:
    training_dataset = np.zeros((0, 0)) # Nothing in training dataset
    test_dataset = np.concatenate(tuple(datasets))

  return training_dataset, test_dataset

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

  image_ids = None
  all_pixel_misclfs = None

  # TODO: Handle multiple repetitions
  for metric_name in sorted(list(raw_input_metrics.keys())):
    # Ignore if ids vector instead of metrics
    metric = raw_input_metrics[metric_name]
    if re.match(r'ids[0-9]+', metric_name) != None:
      image_ids = metric
      print("IMAGE IDs", image_ids)
      # TODO: FIX TO WORK WITHOUT FLOAT CAST
      image_ids = image_ids.astype(np.float64).reshape((image_ids.shape[0], 1))
      print("IMAGE IDs", image_ids)
      continue

    if re.match(r'full_net_misclf[0-9]+', metric_name) != None:
      all_pixel_misclfs = metric
      all_pixel_misclfs = all_pixel_misclfs.reshape((all_pixel_misclfs.shape[0], 1))
      print("FULL NET SHAPE", all_pixel_misclfs.shape)
      continue


    # print(metric_name)
    # print(metric.shape)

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

  for p in [features, labels, image_ids, all_pixel_misclfs]:
    print(p.shape)

  metrics_dataset = metrics_to_dataset(features, feature_names, labels, image_ids, all_pixel_misclfs)

  return metrics_dataset

def metrics_to_dataset(features, feature_names, labels, image_ids, all_pixel_misclfs):
  num_images, num_features = features.shape

  # TODO: Ask what happened / Fix
  image_ids = image_ids[:num_images,:]

  metrics_dataset_as_array = np.concatenate([features, labels, image_ids, all_pixel_misclfs], axis=1)
  print(metrics_dataset_as_array.dtype)
  feature_names.append('Label')
  feature_names.append(IMG_ID_KEY)
  feature_names.append(MISCLF_KEY)

  feature_formats = [np.float64 for _ in range(num_features + 1)] + [np.float64] * 2
  datatype = dict(names=feature_names, formats=feature_formats)

  metrics_dataset = metrics_dataset_as_array.view(dtype=datatype,
                                                  type=np.recarray)

  return metrics_dataset
