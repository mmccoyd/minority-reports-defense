## main_metrics.py - Make file with many derived metrics from prediction file
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>,
##                     Steven Chen <scchen@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Main and base class to add derived metrics to prediction file.

Derived classes, in separate files, create the metrics.
Metrics sub classes live in ./metrics/foo.py

Usage:
  Validation images, in ../results/models/models:
  $ python3 -m main_metrics

  Attack images, in ../results/attacks/
  $ python3 -m main_metrics -use-attack

"""

import argparse
import contextlib
import os

from metrics import all_metrics

import numpy as np

from config import DEFAULT_GRIDSBASE
from config import DEFAULT_GRIDS_VALIDATION, DEFAULT_GRIDS_ATTACK

def main(args) -> None:
  """
  Parse input file, create metrics file from it.
  """
  # pylint: disable=too-many-locals
  # Input file for validation or attack predicts
  file = DEFAULT_GRIDS_ATTACK if args.use_attack else DEFAULT_GRIDS_VALIDATION
  args.predicts = os.path.join(DEFAULT_GRIDSBASE, file)

  link = os.path.join(DEFAULT_GRIDSBASE,
                      os.path.splitext(file)[0] + '_metrics.npz')

  # Get real predicts file name
  args.predicts = os.path.realpath(args.predicts)

  # Read .npz file, get config data
  input_data = np.load(args.predicts)
  config = input_data['config'][0].view(np.recarray)

  # For each repeat, add metrics
  res_dict = {}
  for rep in [0] if args.use_attack else range(config.repeats):

    full_net_preds = input_data['full_net{}'.format(rep)].astype(np.float32)
    grid_preds = input_data['grid{}'.format(rep)].astype(np.float32)

    # instantiate that class
    for _metric_type, metric_class in all_metrics.METRICS.items():
      metric = metric_class(full_net_preds, grid_preds)
      metric_names = metric.get_metric_names()
      metrics_data = metric.get_metrics()
      for i, metric_name in enumerate(metric_names):
        data = metrics_data[:, i]
        data = data.reshape(data.shape[0], 1)
        res_dict['metric_{}{}'.format(metric_name, rep)] = (data)

    # Save IDs of each image
    # TODO: Make sure generalizes for all images
    img_ids = input_data['perm{}'.format(rep)].astype(np.int32)
    res_dict['ids{}'.format(rep)] = img_ids

    full_net_preds = np.argmax(full_net_preds)
    true_labels = input_data['true{}'.format(rep)].astype(np.int32)

    full_net_misclassifications = full_net_preds != true_labels
    res_dict['full_net_misclf{}'.format(rep)] = full_net_misclassifications

  # Save metrics. Symlink it.
  head, tail = os.path.split(args.predicts)
  base, _ = os.path.splitext(tail)
  npz_file = os.path.join(head, base + '_metrics.npz')
  np.savez_compressed(npz_file, **res_dict)
  with contextlib.suppress(FileNotFoundError):
    os.remove(link)
  os.symlink(npz_file, link)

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
