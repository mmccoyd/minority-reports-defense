## main_vote_grid.py - Print predict grids and cross grids as diagnosis
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Load predict grid file and print some image predictions.

Usage:

On validation in ../results/predicts/grids_validation[_cross].npz
 python3 -m plot.report_predicts

On attacks in ../results/predicts/grids_attacks[_cross].npz
 python3 -m plot.report_predicts -attacks

"""

import argparse
import numpy as np

import data.util

PRED_FILE = "../results/predicts/grids_validation.npz"
CROSS_FILE = "../results/predicts/grids_validation_cross.npz"

PRED_FILE_ATTACK = "../results/predicts/grids_attacks.npz"
CROSS_FILE_ATTACK = "../results/predicts/grids_attacks_cross.npz"

VOTE_SIZE = 3

def print_predict(image_predict, attack_col = None, attack_row = None,
                  target = None) -> None:
  """Print labels for one slice of predict grid."""
  rows, cols, labels = image_predict.shape
  labels = image_predict.argmax(axis=2)
  conf = np.amax(image_predict, axis=2)
  if target:
    print(' Target {}, attack col {} row {}'.format(
      target, attack_col, attack_row))
  for row in range(rows):
    if attack_row and (row == attack_row - VOTE_SIZE + 1 or
                       row == attack_row + 1):
      print()
    for col in range(cols):
      if attack_col and (col == attack_col - VOTE_SIZE + 1 or
                         col == attack_col + 1):
        print('  ', end='')
      print('{lab:d} {conf:3.2f}  '.format(lab=labels[row, col],
                                           conf=conf[row, col]), end='')
    print()

def print_cross(cross_grid) -> None:
  """Print cross entropy grid for one image."""
  rows, cols = cross_grid.shape
  for row in range(rows):
    for col in range(cols):
      print('{:3.2f}  '.format(cross_grid[row, col]), end='')
    print()

def print_least_max():
  """Old code to print least and max, need to fix"""
  # print least and most cross entropy
  least = cross_maxes.argmin()
  print('Least cross', least, cross_maxes[least])
  #print_predict(predictions[least])
  most = cross_maxes.argmax()
  print('Most cross', most, cross_maxes[most])
  #print_predict(predictions[most])


def main(args):

  # Load files with prediction and cross
  soft_data = np.load(PRED_FILE_ATTACK if args.attacks else PRED_FILE)
  cross_data = np.load(CROSS_FILE_ATTACK if args.attacks else CROSS_FILE)

  # If pred has attacks, load their info
  print(soft_data.files)
  attacks = None
  if 'attack0' in soft_data.files:
    attacks = soft_data['attack0'].view(np.recarray)

  # Get soft and cross
  true_label = soft_data['true0']
  full_net = np.argmax(soft_data['full_net0'], 1)
  full_conf = np.max(soft_data['full_net0'], 1)
  soft = soft_data['grid0']
  cross_partfull = cross_data['cross_partfull0']
  cross_full = cross_data['cross_full0']

  # Asserts
  print('soft shape', soft.shape)
  num_imgs = soft.shape[0]

  # Get max cross
  maxes = np.amax(cross_partfull, axis=(1, 2))
  assert maxes.shape == (num_imgs,)
  print('maxes shape', maxes.shape, maxes[:5])

  # Get indexes to sort by maxcross
  arg_sort = np.argsort(maxes)
  print('arg soft shape', arg_sort.shape)

  # Sort soft and cross by max cross
  #soft = soft[arg_sort]
  #maxes = maxes[arg_sort]

  # Select just those with high cross
  odds = maxes > 0.25
  odd_ims = soft[odds]
  print('odd images shape', odd_ims.shape)

  for i, (img, true_lab, pred_lab, pred_conf,  max_cross,
          cross_partfull, cross_full) in enumerate(
      zip(odd_ims, true_label[odds], full_net[odds], full_conf[odds],
          maxes[odds], cross_partfull[odds], cross_full[odds])):
    print(('True Label: {}\n'
           ' Pred Label: {}, conf: {:3.2f} for full network\n'
           ' Max cross {}').format(
             true_lab, pred_lab, pred_conf, max_cross))
    if attacks is not None:
      print_predict(img, attacks[i].col, attacks[i].row, attacks[i].target)
    else:
      print_predict(img)

    for lab, cros in zip(['vs part and fully', 'vs fully'],
                    [cross_partfull, cross_full]):
      print(lab)
      print_cross(cros)
      cross = (cros - 1)/2
      print(data.util.img_to_str(
        cros, intensity_map=np.array(list(" ▁▂▃▄▅▆▇█"))))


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
