## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>,
##                          Steven Chen <scchen@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Create all metrics and store in metrics store, using metrics API's.

Uses data API to get id's. But that is incomplete for attack data.

Uses prediction API to get all-pixel and grid predictions from stores at:
  ../../results/store_base
  ../../results/store_base_attack  # Optional

Uses metrics MetricsFactory and MetricsStore APIs to create and store metrics.

Example usage:
  $ python3 -m metrics.main_metrics -use-attack

TODO not getting/using id's and original labels of attacks
"""

import argparse
import contextlib
import os

import numpy as np

from config import RESULTS_BASE

import data
import metrics
import prediction

SLICE = slice(0, None)  # Just play with first few predictions

def get_data_from_store(data_store, preds_store, rep, is_attack=False):
  """
  Get data from data and prediction stores (which are likely the same...).
  """
  # Get predictions, all-pixel and grid
  pred_store = prediction.get_store(preds_store)
  all_pixel_preds, names = pred_store.get_pred(rep, prediction.Part.whole,
                                                all_pixel=True)
  grid_preds, _ = pred_store.get_pred(rep, prediction.Part.whole,
                                      all_pixel=False)

  n = all_pixel_preds.shape[0]

  # Get IDs and true labels
  if is_attack:
    #TODO: Check what perm and true should be? Orig grid_attcks.npz had these
    perm, true = np.zeros((n,)), np.zeros((n,))

  else:
    dataset = data.restore_store(data_store)
    gen_fact = dataset.load_gen_factory(rep)
    data_recs = gen_fact.get_data(gen_fact.slice_valid)

    cols = data_recs.dtype.names

    perm, true = data_recs[cols[0]], data_recs[cols[1]]

  n = min(all_pixel_preds.shape[0], perm.shape[0])

  all_pixel_preds = all_pixel_preds[:n, :]
  grid_preds = grid_preds[:n, :]
  perm = perm[:n]
  true = true[:n]

  return all_pixel_preds, grid_preds, perm, true

def main(args) -> None:
  """
  Get predictions from stores, feed to metric subclasses, save metrics.
  """
  def do(data_name, data_store, pred_store, is_attack):
    """Do for normal or attack predictions"""
    rep = 0

    # Get predictions and original labels
    all_pixel_preds, grid_preds, perm, orig = get_data_from_store(
      data_store, pred_store, rep, is_attack=is_attack)
    print('\nPred name: {}, shape {}:'.format(data_name, all_pixel_preds.shape))

    # Feed data to metrics factory and get metrics
    metrics_data, metrics_names = factory.get_metrics(all_pixel_preds[SLICE],
                                                      grid_preds[SLICE])
    # Save metrics to store
    metric_store = metrics.get_store(pred_store)
    metric_store.save_metrics(metrics_names, metrics_data, 0)

  # Create metrics factory
  factory = metrics.create_factory()

  # Find metrics: benign and attack
  do('validation', os.path.join(RESULTS_BASE, 'store_base'),
     os.path.join(RESULTS_BASE, 'store_base'), False)
  if args.use_attack:
    do('attack', os.path.join(RESULTS_BASE, 'store_base_attack'),
       os.path.join(RESULTS_BASE, 'store_base_attack'), True)


def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(add_help=True, description=__doc__)

  parser.add_argument(
    '-use-attack', action='store_true',
    help="Use attack prediction file.",
  )

  args = parser.parse_args()
  main(args)

if __name__ == '__main__':
  parse_args()
