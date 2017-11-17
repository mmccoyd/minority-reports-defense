## main_vote_grid.py - Print predict grids and cross grids as diagnosis
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Load prediction and cross entropy files and print some image predictions.

Usage:

On validation in ../results/predicts/grids_validation[_cross].npz
 python3 -m plot.report_predicts

On attacks in ../results/predicts/grids_attacks[_cross].npz
 python3 -m plot.report_predicts -attacks
"""

import argparse
import os.path
from os import makedirs

import numpy as np

from config import VOTE_SIZE
from config import DEFAULT_GRIDSBASE
from config import DEFAULT_GRIDS_VALIDATION, DEFAULT_GRIDS_ATTACK
from config import DEFAULT_CROSS_VALIDATION, DEFAULT_CROSS_ATTACK
from config import PLOTS_VALIDATION, PLOTS_ATTACKS
from plot.hinton import grid_picture
from plot.util import grid2str, cross_ent2str

STICKER_SIZE = 6

PRED_FILE = os.path.join(DEFAULT_GRIDSBASE, DEFAULT_GRIDS_VALIDATION)
CROSS_FILE = os.path.join(DEFAULT_GRIDSBASE, DEFAULT_CROSS_VALIDATION)

PRED_FILE_ATTACK = os.path.join(DEFAULT_GRIDSBASE, DEFAULT_GRIDS_ATTACK)
CROSS_FILE_ATTACK = os.path.join(DEFAULT_GRIDSBASE, DEFAULT_CROSS_ATTACK)

def main(args):
  """Present grid prediction data and derived information."""
  # pylint: disable=too-many-locals

  # Make output directory
  makedirs(PLOTS_ATTACKS if args.attacks else PLOTS_VALIDATION, exist_ok=True)

  # Load prediction and cross entropy files
  soft_data = np.load(PRED_FILE_ATTACK if args.attacks else PRED_FILE)
  cross_data = np.load(CROSS_FILE_ATTACK if args.attacks else CROSS_FILE)

  # Access prediction data
  soft_max = soft_data['grid0']
  num_preds, rows, cols, _ = soft_max.shape

  # Check same number of images
  assert cross_data['cross_full0'].shape[0] == num_preds, (
    'pred:', num_preds, 'cross:', cross_data['cross_full0'].shape)

  # Access attack data, if attacks
  attacks = None
  if 'attack0' in soft_data.files:
    attacks = soft_data['attack0'].view(np.recarray)
    assert attacks.dtype.names[:2] == ('col', 'row'), attacks.dtype.names


  # Find max cross entropy
  max_cross = np.amax(cross_data['cross_full0'], axis=(1, 2))
  assert max_cross.shape == (num_preds,), max_cross.shape

  # Select just those with high cross
  odds = max_cross > 2
  print('odd predictions shape', soft_max[odds].shape)

  col, row, _target = None, None, None
  metric_grid = np.zeros(soft_max.shape[1:3], dtype=np.int8)
  for i, (
      img_num, true_lab,
      full_img_soft, full_img_lab, full_img_conf,
      max_cross,
      grid_soft,
      cross
  ) in enumerate(
    zip(
      soft_data['perm0'][odds], soft_data['true0'][odds],

      soft_data['full_net0'][odds],
      np.argmax(soft_data['full_net0'][odds], 1),
      np.max(soft_data['full_net0'][odds], 1),

      max_cross[odds],
      soft_max[odds],
      cross_data['cross_full0'][odds])):

    header = ('Id: {}, True Label: {}\n'
           ' Pred Label: {}, conf: {:3.2f} for full network\n'
           ' Max cross {}').format(
             img_num, true_lab, full_img_lab, full_img_conf, max_cross)
    print(header)

    #if int(max_cross * 100) != 457:
    #  continue

    # Get attack data, if attack
    if attacks is not None:
      col, row, _size, _target = attacks[odds][i] # need to swap define order


    # Print predictions
    print('Predictions')
    labels = grid_soft.argmax(axis=2)
    labels = np.array([[str(l) for l in r] for r in labels])
    pred_str = grid2str(np.amax(grid_soft, axis=2), labels, row, col, VOTE_SIZE)
    print(pred_str)

    # Print cross entropy
    print('Cross vs full')
    labels = np.array([[' '] * cols for _ in range(rows)])
    cross_str = grid2str(cross, labels, row, col, VOTE_SIZE)
    print(cross_str)


    arg_max_cross = np.unravel_index(np.argmax(cross), cross.shape)
    print(arg_max_cross)
    cross_det = cross_ent2str(grid_soft, arg_max_cross, VOTE_SIZE,
                              full_img_soft)
    print(cross_det)


    # Show some pictures
    if i < 100:
      metric_grid[1:1 + rows - 2, 1:1 + cols - 2] = (
        np.clip(np.floor(cross), 0, 5))
      outdir = PLOTS_VALIDATION if col is None else PLOTS_ATTACKS
      grid_picture(grid_soft,
                   full_img_soft,
                   true_lab,
                   (header +
                    '\nPrediction grid\n' + pred_str +
                    'Metric grid\n' + cross_str + '\n' +
                    'Cross entropy details \n' + cross_det),
                   outdir,
                   max_cross,
                   metric_grid,
                   col, row, VOTE_SIZE, STICKER_SIZE)


def parse_args() -> None:
  """Parse arguments. Interface from command line to argument passing."""
  parser = argparse.ArgumentParser(
    add_help=True, description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter)

  parser.add_argument(
    '-attacks', action='store_true',
    help="Use attack prediction and cross validation grids"
    "(default: %(default)s)",
  )

  args = parser.parse_args()
  main(args)
  print('Done. Report predicts.')

if __name__ == '__main__':
  parse_args()
