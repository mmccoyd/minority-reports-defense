## main_classify_metrics.py - Given metric files from main_metrics,
## runs them through a random forest classifier
##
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
from main_compile_metrics import build_datasets, dataset_to_random_forest_inputs

from sklearn.ensemble import RandomForestClassifier

def main(args) -> None:
  """
  Parse inputted metric files, then build into dataset,
  run through random forest classifier, and evaluate.
  """
  random_forest = RandomForestClassifier(n_estimators=args.num_trees)

  attack_files = args.attack_files
  validation_files = args.val_files

  # TODO: check if any file is a directory, and get all files in that directory

  training_dataset, test_dataset, features = build_datasets(attack_files, validation_files)

  training_data, training_labels = dataset_to_random_forest_inputs(training_dataset)
  test_data, test_labels = dataset_to_random_forest_inputs(test_dataset)

  random_forest.fit(training_data, training_labels)

  training_acc = random_forest.score(training_data, training_labels)
  test_acc = random_forest.score(test_data, test_labels)

  print("_____________ACCURACIES_________________")
  print("Training accuracy:", training_acc)
  print("Test accuracy:", test_acc)

  print("Num training samples:", training_data.shape[0])
  print("Num testing samples:", test_data.shape[0])

  print("_____________FEATURES___________________")
  print("Num Features", random_forest.n_features_)

  features_and_importances = zip(features, random_forest.feature_importances_)
  for feature, importance in sorted(features_and_importances, reverse=True):
    print(feature, importance)

  #TODO: Save random forest into pickle to resume training

#TODO: Implement another choice to load Random Forest and feed it another set of metrics data to classify
# And report accuracy


def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(add_help=True, description=__doc__)

  # Add flag -a for specifying attack files
  parser.add_argument('--attack-files', nargs='*',
                      help='metric files/directory of attack images for classifier')

  # Add flag -v for specifying validation files
  parser.add_argument('--val-files', nargs='*',
                      help='metric files/directory of validation images for classifier')

  # Add flag -n for specifying number of decision trees in random forest
  parser.add_argument('--num-trees', type=int, default=10,
                      help='number of trees in random forest for classifier')

  args = parser.parse_args()
  main(args)

if __name__ == '__main__':
  parse_args()
