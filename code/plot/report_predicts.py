## main_vote_grid.py - Print predict grids and cross grids as diagnosis
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Load predict grid file and print some image predictions.

Usage:

On validation in ../results/predicts/grids_validation[_cross].npz
 python3 -m plot.report_predicts

On attacks in ../results/predicts/grids_attacks[_cross].npz
 python3 -m plot.report_predicts -attacks

"""

import argparse
import os.path

import numpy as np

from config import VOTE_SIZE, vote_start_end
from config import DEFAULT_GRIDSBASE
from config import DEFAULT_GRIDS_VALIDATION, DEFAULT_GRIDS_ATTACK
from config import DEFAULT_CROSS_VALIDATION, DEFAULT_CROSS_ATTACK
from config import PLOTS_VALIDATION, PLOTS_ATTACKS
from plot.hinton import grid_picture

STICKER_SIZE = 6

PRED_FILE = os.path.join(DEFAULT_GRIDSBASE, DEFAULT_GRIDS_VALIDATION)
CROSS_FILE = os.path.join(DEFAULT_GRIDSBASE, DEFAULT_CROSS_VALIDATION)

PRED_FILE_ATTACK = os.path.join(DEFAULT_GRIDSBASE, DEFAULT_GRIDS_ATTACK)
CROSS_FILE_ATTACK = os.path.join(DEFAULT_GRIDSBASE, DEFAULT_CROSS_ATTACK)

def print_in_grid(vals: np.ndarray, labels: np.ndarray=None,
                  attack_col: int = None, attack_row: int = None) -> None:
  """Print floats and labels separating out any attack area."""
  # Parse input
  rows, cols = vals.shape
  if labels is None:
    labels = np.array([[' '] * cols for _ in range(rows)])

  # Print in grid
  for row in range(rows):
    if attack_row and row in vote_start_end(attack_row, VOTE_SIZE):
      print()
    for col in range(cols):
      if attack_col and col in vote_start_end(attack_col, VOTE_SIZE):
        print('  ', end='')
      print('{lab:s} {val:3.2f}  '.format(lab=labels[row, col],
                                          val=vals[row, col]), end='')
    print()

def print_cross(cross_grid) -> None:
  """Print cross entropy grid for one image."""
  rows, cols = cross_grid.shape
  for row in range(rows):
    for col in range(cols):
      print('{:3.2f}  '.format(cross_grid[row, col]), end='')
    print()

def main(args):
  """Present grid prediction data and derived information."""
  # pylint: disable=too-many-locals
  # Load files with prediction and cross
  soft_data = np.load(PRED_FILE_ATTACK if args.attacks else PRED_FILE)
  cross_data = np.load(CROSS_FILE_ATTACK if args.attacks else CROSS_FILE)

  # Get soft data
  true_label = soft_data['true0']
  full_net = np.argmax(soft_data['full_net0'], 1)
  full_conf = np.max(soft_data['full_net0'], 1)
  soft = soft_data['grid0']
  num_imgs = true_label.shape[0]

  # Get cross data
  cross_full = cross_data['cross_full0']
  assert cross_full.shape[0] == num_imgs, ('pred:', num_imgs,
                                           'cross:', cross_full.shape)

  # Make output directories
  os.makedirs(PLOTS_VALIDATION, exist_ok=True)
  os.makedirs(PLOTS_ATTACKS, exist_ok=True)

  # Get grid size
  _, rows, cols, _ = soft.shape

  # Get max cross
  maxes = np.amax(cross_full, axis=(1, 2))
  assert maxes.shape == (num_imgs,), maxes.shape
  print('maxes shape', maxes.shape, maxes[:5])

  # Get indexes to sort by maxcross
  arg_sort = np.argsort(maxes)
  print('arg soft shape', arg_sort.shape)

  # Sort soft and cross by max cross
  #soft = soft[arg_sort]
  #maxes = maxes[arg_sort]

  # Select just those with high cross
  odds = maxes > 4
  _odd_ims = soft[odds]
  print('odd images shape', soft[odds].shape)

  # If pred has attacks, load their info
  print(soft_data.files)
  attacks = None
  if 'attack0' in soft_data.files:
    attacks = soft_data['attack0'].view(np.recarray)
    attacks = attacks[odds]

  col, row, _target = None, None, None
  for i, (
      true_lab, pred_lab, pred_conf,
      max_cross,
      soft_,
      cross_full) in enumerate(
        zip(
          true_label[odds], full_net[odds], full_conf[odds],
          maxes[odds],
          soft[odds],
          cross_full[odds])):

    print(('True Label: {}\n'
           ' Pred Label: {}, conf: {:3.2f} for full network\n'
           ' Max cross {}').format(
             true_lab, pred_lab, pred_conf, max_cross))

    # Get attack data, if attack
    if attacks is not None:
      col, row, _target = attacks[i].col, attacks[i].row, attacks[i].target

    # Predicts
    print('Predictions')
    labels = soft_.argmax(axis=2)
    labels = np.array([[str(l) for l in r] for r in labels])
    print_in_grid(np.amax(soft_, axis=2), labels, col, row)

    # Cross full
    print('Cross vs full')
    labels = np.array([[' '] * cols for _ in range(rows)])
    print_in_grid(cross_full, labels, col, row)

    # Show some pictures
    if i < 100:
      outdir = PLOTS_VALIDATION if col is None else PLOTS_ATTACKS
      grid_picture(soft_, max_cross, outdir, col, row, VOTE_SIZE, STICKER_SIZE)

      #cross = (cros - 1)/2
      #print(data.util.img_to_str(
      #  cros, intensity_map=np.array(list(" ▁▂▃▄▅▆▇█"))))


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
