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

import data as d
from metrics import all_metrics
import metrics
import forest
import prediction

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from collections import OrderedDict

from config import DEFAULT_GRIDSBASE
from config import DEFAULT_GRIDS_VALIDATION, DEFAULT_GRIDS_ATTACK

PICKLE_CLASSIFIER_NAME = "classifier"
PICKLE_METADATA_NAME = "metadata"

DEFAULT_FORESTS_BASE = "../../results/forests"
PICKLE_LINK = os.path.join(DEFAULT_FORESTS_BASE, "forest.pkl")

DEFAULT_ATTACK = '../../results/attacks'
DEFAULT_VALIDATION = '../../results/preds'
DEFAULT_DATA = '../../results/models'

def get_data_from_store(data_store, preds_store, rep, is_attack=False):
  # Get full net and grid predictions
  pred_store = prediction.get_store(preds_store)
  full_net_preds = pred_store.get_pred(rep, prediction.Part.valid, all_pixel=True)
  grid_preds = pred_store.get_pred(rep, prediction.Part.valid, all_pixel=False)

  n = full_net_preds.shape[0]

  # Get IDs and true labels
  if is_attack:
    #TODO: Check what perm and true should be? Original grid_attcks.npz had these
    perm, true = np.zeros((n,)), np.zeros((n,))

  else:
    dataset = d.restore(data_store)
    gen_fact = dataset.load_gen_factory(rep)
    data = gen_fact.get_data()

    cols = data.dtype.names

    perm, true = data[cols[0]], data[cols[1]]

  n = min(full_net_preds.shape[0], perm.shape[0])

  full_net_preds = full_net_preds[:n, :]
  grid_preds = grid_preds[:n, :]
  perm = perm[:n]
  true = true[:n]

  return full_net_preds, grid_preds, perm, true

def get_default_data(args, from_file, rep):
  input_data = np.load(from_file)

  full_net_preds = input_data['full_net{}'.format(rep)].astype(np.float32)
  grid_preds = input_data['grid{}'.format(rep)].astype(np.float32)
  perm = input_data['perm{}'.format(rep)].astype(np.int32)
  true = input_data['true{}'.format(rep)].astype(np.int32)

  # TODO: for attack images, technically don't need perm nor true
  # TODO: If attack data, then use attack API, otherwise use model/data/predicts API
  # TODO: Add Won's metric to metrics module

  if from_file == DEFAULT_VALIDATION:
    dataset = d.restore(DEFAULT_VAL_DATA)
    gen_fact = dataset.load_gen_factory(rep)
    data = gen_fact.get_data()

    cols = data.dtype.names

    print(full_net_preds.shape)
    print(perm.shape)

    perm, true = data[cols[0]], data[cols[1]]

    pred_store = prediction.get_store(DEFAULT_VAL_PREDS)
    full_net_preds = pred_store.get_pred(rep, d.Part.val1, all_pixel=True)
    grid_preds = pred_store.get_pred(rep, d.Part.val1, all_pixel=False)

    n = min(full_net_preds.shape[0], perm.shape[0])

    full_net_preds = full_net_preds[:n,:]
    grid_preds = grid_preds[:n,:]
    perm = perm[:n]
    true = true[:n]

  return full_net_preds, grid_preds, perm, true


def main(args) -> None:
  """
  Parse inputted metric files, then build into dataset,
  run through random forest classifier, and evaluate.
  """
  attack_store = DEFAULT_ATTACK if args.default else args.attack_store
  validation_store = DEFAULT_VALIDATION if args.default else args.val_store
  data_store = DEFAULT_DATA if args.default else args.data_store
  data = [
    ('attack', attack_store, True),
    ('validation', validation_store, False)
  ]

  for rep in range(args.reps):

    # Convert data into metrics
    factory = metrics.create_factory()
    for data_name, preds_store, is_attack in data:
      full_net_preds, grid_preds, perm, true = get_data_from_store(data_store, preds_store, is_attack)
      factory.add(data_name, full_net_preds, grid_preds, perm, true, is_attack)

    datasets = factory.get_datasets()

    # store = foreststore.ForestStore(os.path.join(DEFAULT_FORESTS_BASE, args.experiment))

    store_path = os.path.join(DEFAULT_FORESTS_BASE, args.experiment)

    if args.train:
      # TODO: Make sure that data is permuted and save the permutation
      forest_model = forest.create_forest(store_path)
      forest_model.train_experiment(datasets, prop_training=0.9, rep=rep)
    else:
      forest_model = forest.create_forest(store_path, load_from=args.pickle)
      forest_model.test_experiment(datasets, rep=rep)


def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(add_help=True, description=__doc__)

  # Add flag -a for specifying attack files
  parser.add_argument(
    '--attack_store', type=str,
    help='datastore for attack images for classifier')

  # Add flag -v for specifying validation files
  parser.add_argument(
    '--val_store', type=str,
    help='datastore for validation images for classifier')

  # Add flag -n for specifying number of decision trees in random forest
  parser.add_argument('--num-trees', type=int, default=10,
                      help='number of trees in random forest for classifier')

  parser.add_argument('--reps', type=int, default=1,
                      help='number of repetitions')

  # Add flag -t for whether to train or test on data
  parser.add_argument(
    '--train', action='store_true',
    help='use the attack/validation files to train a new classifier')

  # Add flag -t for whether to train or test on data
  #TODO: Where to load pickle from by default
  parser.add_argument(
    '--pickle', type=str,
    help='path to pickle to unpack classifier from')

  parser.add_argument(
    '--data_store', type=str, default=DEFAULT_DATA,
    help='Name data permutation is stored under, likely a directory')


  parser.add_argument(
    '--experiment', type=str,
    help='name of experiment')

  parser.add_argument(
    '--default', action='store_true',
    help='use default data')


  args = parser.parse_args()
  main(args)

if __name__ == '__main__':
  parse_args()
