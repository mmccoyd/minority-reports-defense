## Copyright (C) 2017, Steven Chen <scchen@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Feeds metrics data into random forest classifier to distinguish
between validation and attack images.

Usage:
  $ python3 -m main_classify_metrics
    [--attack-files <file1 file2...>]
    [--val-files <file1 file2...>]
    [--num-trees N]
"""

import argparse
import pickle
import datetime
import os
import contextlib
import numpy as np

from metrics.util_metrics import build_datasets, dataset_to_random_forest_inputs, build_features, compile_datasets
from metrics import metrics
from .foreststore import ForestStore

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from collections import OrderedDict

PICKLE_CLASSIFIER_NAME = "classifier"
PICKLE_METADATA_NAME = "metadata"

class Forest():
  # datastore param, and new_or_not
  def __init__(self, store, load_from=None):
    # TODO: Finish
    self.store = store

    if load_from is None:
      self.forest = RandomForestRegressor()
      self.metadata = None
      self.trained = False
    else:
      self.forest, self.metadata = load_classifier(load_from)
      self.trained = True

  # datasets = {'d1' : dataset1, 'd2' : dataset2...}
  def train_experiment(self, datasets, datasets_desc="", experiment_name=None, prop_training=0.9, rep=-1):
    training_dataset, test_dataset = self.train(datasets, prop_training=prop_training)

    datasets = OrderedDict({
      "Training": training_dataset,
      "Test": test_dataset
    })

    results, misclassified = self.evaluate(datasets, find_misclassified=True)

    training_acc, test_acc = results["Training"][0], results["Test"][0]
    training_non_misclf_acc, test_non_misclf_acc = results["Training"][1], results["Test"][1]

    num_training, num_test = training_dataset.shape[0], test_dataset.shape[0]

    metadata = {
      "training_accuracy": training_acc,
      "test_accuracy": test_acc,
      "num_training": num_training,
      "num_test": num_test,
      "description" : datasets_desc
    }

    self.metadata = metadata

    if experiment_name is None:
      model_info = [
        "acc", str(training_acc)[:5], str(test_acc)[:5],
        "split", str(num_training), str(num_test),
        datasets_desc
      ]

      now = datetime.datetime.now()
      timestamp = now.strftime("%Y%m%d_%H%M%S")

      experiment_name = "_".join(["forest", timestamp] + model_info)

    # TODO: handle repetitions
    pickle_name = experiment_name + ".pkl"
    self.store.save_forest(self, pickle_name, metadata=metadata, rep=rep)

    log_name = experiment_name + ".txt"
    self.store.log_results(log_name, self.forest, datasets, results, misclassified, rep=rep)

  def test_experiment(self, datasets, experiment_name="", rep=-1):
    datasets = OrderedDict(datasets)

    results, misclassified = self.evaluate(datasets, find_misclassified=True)

    log_name = experiment_name + ".txt"
    self.store.log_results(log_name, self.forest, datasets, results, misclassified, rep=rep)


  def train(self, datasets, prop_training=0.9):
    datasets = list(datasets.values())

    training_dataset, test_dataset = compile_datasets(datasets, prop_training=0.9)

    training_data, training_labels, _, _ = dataset_to_random_forest_inputs(training_dataset)
    self.forest.fit(training_data, training_labels)

    return training_dataset, test_dataset

  def test(self, datasets):
    _, test_dataset = compile_datasets(datasets, for_training=False)
    data, _, _, _ = dataset_to_random_forest_inputs(test_dataset)
    return self.forest.predict(data)

  def evaluate(self, datasets, find_misclassified=False):
    random_forest = self.forest
    accuracies = []
    non_misclf_accuracies = []
    misclassified = set([])

    for dataset_type, dataset in datasets.items():
      data, labels, ids, misclfs = dataset_to_random_forest_inputs(dataset)
      num_samples = data.shape[0]

      if not find_misclassified:
        accuracy = random_forest.score(data, labels)
      else:
        predictions = random_forest.predict(data)
        predictions = np.round(predictions)

        # TODO: Vectorize
        total_misses, non_misclf_misses = 0, 0
        for prediction, label, img_id, misclf in zip(predictions, labels, ids, misclfs):
          if prediction != label:
            img_id = int(img_id[0])
            misclassified.add(str(int(img_id)) + "_" + dataset_type)

            total_misses += 1
            if not misclf:
              non_misclf_misses += 1

        accuracy = 1 - total_misses / num_samples

        non_misclf_accuracy = 1 - non_misclf_misses / num_samples
        non_misclf_accuracies.append(non_misclf_accuracy)

      accuracies.append(accuracy)

    results = {}
    for dataset_name, acc, non_misclf_acc in zip(datasets.keys(), accuracies, non_misclf_accuracies):
      results[dataset_name] = (acc, non_misclf_acc, datasets[dataset_name].shape[0])

    return results, misclassified

  def save(self, pickle_name, metadata={}):
    save_classifier(self.forest, pickle_name, metadata)

def save_classifier(clf, pickle_filename, metadata={}):
  clf_string = pickle.dumps(clf)
  clf_pickle = {
    PICKLE_CLASSIFIER_NAME : clf_string,
    PICKLE_METADATA_NAME : metadata
  }

  pickle_file = open(pickle_filename, "wb")
  pickle.dump(clf_pickle, pickle_file)
  pickle_file.close()

def load_classifier(pickle_filename):
  pickle_file = open(pickle_filename, "rb")
  clf_pickle = pickle.load(pickle_file)

  clf_string = clf_pickle[PICKLE_CLASSIFIER_NAME]
  clf_metadata = clf_pickle[PICKLE_METADATA_NAME]

  clf = pickle.loads(clf_string)
  pickle_file.close()
  return clf, clf_metadata
