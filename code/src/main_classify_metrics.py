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

from util_metrics import build_datasets, dataset_to_random_forest_inputs, build_features

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from collections import OrderedDict

PICKLE_CLASSIFIER_NAME = "classifier"
PICKLE_METADATA_NAME = "metadata"

DEFAULT_FORESTS_BASE = "../../results/forests"
PICKLE_LINK = os.path.join(DEFAULT_FORESTS_BASE, "forest.pkl")

def main(args) -> None:
  """
  Parse inputted metric files, then build into dataset,
  run through random forest classifier, and evaluate.
  """
  if args.train:
    train(args)
  else:
    test(args)


def train(args):
  # random_forest = RandomForestClassifier(n_estimators=args.num_trees)
  random_forest = RandomForestRegressor(n_estimators=args.num_trees, max_depth=2)

  # TODO: check if any file is a directory, and get all files in that directory

  # 1) Iterate through attack/validation files, build features, concatenate
  attack_dataset, validation_dataset, features = build_features(
    args.attack_files, args.val_files)

  # TODO: Save the split, which images are in training and which are in test
  training_dataset, test_dataset = build_datasets(attack_dataset,
                                                  validation_dataset)

  num_training, num_test = training_dataset.shape[0], test_dataset.shape[0]
  num_attack, num_validation = attack_dataset.shape[0], validation_dataset.shape[0]

  training_data, training_labels, _, _ = dataset_to_random_forest_inputs(
    training_dataset)

  random_forest.fit(training_data, training_labels)

  datasets = OrderedDict({
    "Training": training_dataset,
    "Test": test_dataset
  })

  results, misclassified = evaluate_rf(random_forest, datasets, find_misclassified=True)

  training_acc, test_acc = results["Training"][0], results["Test"][0]
  training_non_misclf_acc, test_non_misclf_acc = results["Training"][1], results["Test"][1]

  # training_acc = random_forest.score(training_data, training_labels)
  # test_acc = random_forest.score(test_data, test_labels)

  metadata = {
    "attack_files" : args.attack_files,
    "validation files" : args.val_files,
    "training_accuracy" : training_acc,
    "test_accuracy" : test_acc,
    "num_training" : num_training,
    "num_test" : num_test,
    "num_attack" : num_attack,
    "num_validation" : num_validation
  }

  pickle_info = [
    "acc", str(training_acc)[:5], str(test_acc)[:5],
    "split", str(num_training), str(num_test),
    "attval", str(num_attack), str(num_validation)
  ]

  now = datetime.datetime.now()
  timestamp = now.strftime("%Y%m%d_%H%M%S")

  pickle_name = "_".join(["forest", timestamp] + pickle_info) + ".pkl"
  pickle_name = os.path.join(DEFAULT_FORESTS_BASE, pickle_name)

  save_classifier(random_forest, pickle_name, metadata)

  with contextlib.suppress(FileNotFoundError):
    os.remove(PICKLE_LINK)
  os.symlink(pickle_name, PICKLE_LINK)

  log_name = "_".join(["forest", timestamp] + pickle_info) + ".txt"
  log_name = os.path.join(DEFAULT_FORESTS_BASE, log_name)
  log_file = open(log_name, 'w+')

  log_data_files(log_file, args, attack_dataset, validation_dataset)
  log_evaluation_and_features(log_file, random_forest, features, results, misclassified)



    # TODO: Save random forest into pickle to resume training
    # TODO: Save in ../results/forests, symlink to forest.pkl
    # Name: Number of training/attack/validation/testing images
    # Name: Save the training, validation accuracies
    # Configs: The metrics files that were used

def test(args):
  # TODO: Implement another choice to load Random Forest
  # and feed it another set of metrics data to classify
  # And report accuracy

  #TODO: Split on attack, validation images
  attack_dataset, validation_dataset, features = build_features(
    args.attack_files, args.val_files)

  _, test_dataset = build_datasets(attack_dataset, validation_dataset, for_training=False)

  datasets = OrderedDict({
    "attack" : attack_dataset,
    "validation" : validation_dataset
  })

  pickle_name = os.path.realpath(PICKLE_LINK)
  if args.pickle is not None:
    pickle_name = args.pickle

  random_forest, metadata = load_classifier(pickle_name)
  results, misclassified = evaluate_rf(random_forest, datasets, find_misclassified=True)

  # Make log file name and file
  log_name = "eval_" + pickle_name.split("/")[-1]
  log_file = open(log_name, "w+")
  log_file.write(pickle_name + "\n")

  log_data_files(log_file, args, attack_dataset, validation_dataset)
  log_evaluation_and_features(log_file, random_forest, features, results, misclassified)

def log_evaluation_and_features(log_file, random_forest, features, results, misclassified):
  features_and_importances = zip(features, random_forest.feature_importances_)
  features_and_importances = sorted(features_and_importances, reverse=True)

  # Include the accuracies
  log_file.write("ACCURACIES\n")
  for dataset_name, result in results.items():
    info = "\t".join([dataset_name] + [str(m) for m in result])
    log_file.write(info + "\n")
    print(info)

  # Include the feature importances
  log_file.write("FEATURES\n")
  log_file.write(str(random_forest.n_features_) + "\n")
  for feature, importance in features_and_importances:
    log_file.write("\t".join([feature, str(importance)]) + "\n")
    print(feature, importance)

  # Include the IDs of images that were misclassified
  log_file.write("MISCLASSIFIED\n")
  for img_id in misclassified:
    log_file.write(str(img_id) + "\n")

def log_data_files(log_file, args, attack_dataset, validation_dataset):
  num_attack, num_validation = attack_dataset.shape[0], validation_dataset.shape[0]

  # Include the attack and validation files tested on
  log_file.write("\t".join(["Attack", str(len(args.attack_files)), str(num_attack)]) + "\n")
  for f in args.attack_files:
    log_file.write(str(f) + "\n")

  log_file.write("\t".join(["Validation", str(len(args.val_files)), str(num_validation)]) + "\n")
  for f in args.val_files:
    log_file.write(str(f) + "\n")


def evaluate_rf(random_forest, datasets, find_misclassified=False):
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


def evaluate(args):
  # TODO: Implement another choice to load Random Forest
  # and feed it another set of metrics data to classify
  # And report accuracy

  is_training = args.train

  # Unpack attack and validation images
  attack_dataset, validation_dataset, features = build_features(
    args.attack_files, args.val_files)

  training_dataset, test_dataset = build_datasets(attack_dataset, validation_dataset, for_training=is_training)

  num_attack, num_validation = attack_dataset.shape[0], validation_dataset.shape[0]
  num_training, num_test = training_dataset.shape[0], test_dataset.shape[0]

  # Load/Train Random Forest Model
  if is_training:
    training_data, training_labels, training_ids = dataset_to_random_forest_inputs(
      training_dataset)

    test_data, test_labels, test_ids = dataset_to_random_forest_inputs(test_dataset)

    random_forest = RandomForestClassifier(n_estimators=args.num_trees)
    random_forest.fit(training_data, training_labels)

    training_acc = random_forest.score(training_data, training_labels)
    test_acc = random_forest.score(test_data, test_labels)

    metadata = {
      "attack_files": args.attack_files,
      "validation files": args.val_files,
      "training_accuracy": training_acc,
      "test_accuracy": test_acc,
      "num_training": num_training,
      "num_test": num_test,
      "num_attack": num_attack,
      "num_validation": num_validation
    }

  else:
    pickle_name = os.path.realpath(PICKLE_LINK)
    if args.pickle is not None:
      pickle_name = args.pickle

    random_forest, metadata = load_classifier(pickle_name)


  # Datasets for evaluation
  if is_training:
    datasets = OrderedDict({
      "Training" : training_dataset,
      "Test" : test_dataset
    })

  else:
    datasets = OrderedDict({
      "attack" : attack_dataset,
      "validation" : validation_dataset
    })

  # Evaluation
  accuracies = []
  non_misclf_accuracies = []
  misclassified = set([])
  # full_net_misclassified =
  for dataset_type, dataset in datasets.items():
    data, labels, ids, misclfs = dataset_to_random_forest_inputs(dataset)
    accuracy = random_forest.score(data, labels)

    accuracies.append(accuracy)
    # TODO: Save predictions?
    predictions = random_forest.predict(data)

    total_misses, non_misclf_misses = 0, 0
    for prediction, label, img_id, misclf in zip(predictions, labels, ids, misclfs):
      # print(img_id)
      if prediction != label:
        # 1) Add to misclassified
        img_id = int(img_id[0])
        misclassified.add(str(int(img_id)) + "_" + dataset_type)

        total_misses += 1
        print("MISCLF", misclf)
        if not misclf:
          non_misclf_misses += 1


        # 2) Get actual label of this image (what number it is) --> argmax of full_net0

        # 3) Get expected label of this image (what number it is) --> value of true0
    non_misclf_accuracy = 1 - non_misclf_misses / predictions.shape[0]
    non_misclf_accuracies.append(non_misclf_accuracy)

  # Save forest if training
  if is_training:
    pickle_info = [
      "acc", str(training_acc)[:5], str(test_acc)[:5],
      "split", str(num_training), str(num_test),
      "attval", str(num_attack), str(num_validation)
    ]



  # 1) Make log file name and file
  log_name = "eval_" + pickle_name.split("/")[-1]
  log_file = open(log_name, "w+")

  # 2) Include the classifier (pickle name) that was tested, the attack and validation files tested on
  log_file.write(pickle_name + "\n")
  log_file.write("\t".join(["Attack", str(len(args.attack_files)), str(num_attack)]) + "\n")
  for f in args.attack_files:
    log_file.write(str(f) + "\n")

  log_file.write("\t".join(["Validation", str(len(args.val_files)), str(num_validation)]) + "\n")
  for f in args.val_files:
    log_file.write(str(f) + "\n")

  # 3) Include the accuracies
  log_file.write("ACCURACIES\n")
  for dataset_name, acc, non_misclf_acc in zip(datasets.keys(), accuracies, non_misclf_accuracies):
    log_file.write("\t".join([dataset_name, str(acc), str(non_misclf_acc), str(datasets[dataset_name].shape[0])]) + "\n")

  # 4) Include the feature importances
  log_file.write("FEATURES\n")
  log_file.write(str(random_forest.n_features_) + "\n")
  features_and_importances = zip(features, random_forest.feature_importances_)
  features_and_importances = sorted(features_and_importances, reverse=True)
  for feature, importance in features_and_importances:
    print(feature, importance)

  for feature, importance in features_and_importances:
    log_file.write("\t".join([feature, str(importance)]) + "\n")

  # 5) Include the IDs of images that were misclassified
  log_file.write("MISCLASSIFIED\n")
  for img_id in misclassified:
    log_file.write(str(img_id) + "\n")


  for dataset_name, acc in zip(datasets.keys(), accuracies):
    print(dataset_name, "\t", acc, "\t", datasets[dataset_name].shape[0])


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


def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(add_help=True, description=__doc__)

  # Add flag -a for specifying attack files
  parser.add_argument(
    '--attack-files', nargs='*',
    help='metric files/directory of attack images for classifier')

  # Add flag -v for specifying validation files
  parser.add_argument(
    '--val-files', nargs='*',
    help='metric files/directory of validation images for classifier')

  # Add flag -n for specifying number of decision trees in random forest
  parser.add_argument('--num-trees', type=int, default=10,
                      help='number of trees in random forest for classifier')

  # Add flag -t for whether to train or test on data
  parser.add_argument(
    '--train', action='store_true',
    help='use the attack/validation files to train a new classifier')

  # Add flag -t for whether to train or test on data
  #TODO: Where to load pickle from by default
  parser.add_argument(
    '--pickle', type=str,
    help='path to pickle to unpack classifier from')



  args = parser.parse_args()
  main(args)

if __name__ == '__main__':
  parse_args()
