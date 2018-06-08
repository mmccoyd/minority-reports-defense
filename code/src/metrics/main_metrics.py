## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>,
##                          Steven Chen <scchen@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Exercise metrics package API, and classes in ./metrics/m_foo.py, as a semi test.

Usage:
  Images in some store, in ../../results/store_base:
  $ python3 -m main_metrics

  Attack images, in ../../results/store_base_attack/   TODO
  $ python3 -m main_metrics -use-attack

  TODO: more fixes needed, but currently accesses data.
"""

import argparse
import contextlib
import os

import numpy as np

import data as d
from metrics import all_metrics, metrics_factory
import metrics
import prediction

def get_data_from_store(data_store, preds_store, rep, is_attack=False):
  """
  Get data from data and prediction stores (which are likely the same...).
  """
  # Get predictions, full net and grid
  pred_store = prediction.get_store(preds_store)
  full_net_preds = pred_store.get_pred(rep, prediction.Part.valid,
                                       all_pixel=True)
  grid_preds = pred_store.get_pred(rep, prediction.Part.valid, all_pixel=False)

  n = full_net_preds.shape[0]

  # Get IDs and true labels
  if is_attack:
    #TODO: Check what perm and true should be? Orig grid_attcks.npz had these
    perm, true = np.zeros((n,)), np.zeros((n,))

  else:
    dataset = d.restore_store(data_store)
    gen_fact = dataset.load_gen_factory(rep)
    data = gen_fact.get_data(gen_fact.slice_valid)

    cols = data.dtype.names

    perm, true = data[cols[0]], data[cols[1]]

  n = min(full_net_preds.shape[0], perm.shape[0])

  full_net_preds = full_net_preds[:n, :]
  grid_preds = grid_preds[:n, :]
  perm = perm[:n]
  true = true[:n]

  return full_net_preds, grid_preds, perm, true


def main(args) -> None:
  """
  Get predictions from store, feed to metric subclasses, print some, save.
  """
  # Pick the default store_base to use
  if args.use_attack:
    args.data_store = '../../results/store_base_attack'  # but has no data
    args.pred_store = '../../results/store_base_attack'
  else:
    args.data_store = '../../results/store_base'
    args.pred_store = '../../results/store_base'

  # Fake defaults
  rep = 0
  data_name = 'Foo'  # TODO validation | attack

  # Get data predictions and original label
  all_pixel_preds, grid_preds, perm, orig = get_data_from_store(
    args.data_store, args.pred_store, rep, is_attack=args.use_attack)
  print('main_metrics: name and shape:', data_name, all_pixel_preds.shape)

  # Create metrics factory and load with data
  factory = metrics.create_factory()

  # Add data and get metrics results
  metrics_data, metrics_names = factory.get_metrics(all_pixel_preds,
                                                    grid_preds)
  print('Factory metric names', metrics_names)
  print('main_metrics: ', 'metrics shape', metrics_data.shape)
  for i in range(10):
    print(i, metrics_data[i])


def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(add_help=True, description=__doc__)

  parser.add_argument(
    '-use-attack', action='store_true',
    help="Use attack prediction file, not validation prediction file.",
  )

  args = parser.parse_args()
  main(args)

if __name__ == '__main__':
  parse_args()
