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

from metrics import all_metrics, metrics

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
  factory = metrics.MetricsFactory()

  for rep in [0] if args.use_attack else range(config.repeats):
    full_net_preds = input_data['full_net{}'.format(rep)].astype(np.float32)
    grid_preds = input_data['grid{}'.format(rep)].astype(np.float32)
    perm = input_data['perm{}'.format(rep)].astype(np.int32)
    true = input_data['true{}'.format(rep)].astype(np.int32)

    factory.add('metrics{}'.format(rep), full_net_preds, grid_preds, perm, true, args.use_attack)

  res_dict = factory.get_datasets()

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
