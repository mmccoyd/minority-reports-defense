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
from typing import Tuple
from math import ceil, floor
import matplotlib.pyplot as plt
import numpy as np

import data.util

PRED_FILE = "../results/predicts/grids_validation.npz"
CROSS_FILE = "../results/predicts/grids_validation_cross.npz"

PRED_FILE_ATTACK = "../results/predicts/grids_attacks.npz"
CROSS_FILE_ATTACK = "../results/predicts/grids_attacks_cross.npz"

VOTE_SIZE = 3

def vote_start_end(attack_pos: int, vote_size) -> Tuple[int, int]:
  """(start, end) of vote top/left that cover attack at pos top/left."""
  return attack_pos - vote_size + 1, attack_pos + 1

def print_in_grid(vals, labels = None,
                  attack_col = None, attack_row = None) -> None:
  """Print floats and labels separating out any attack area."""
  # Parse input
  rows, cols = vals.shape
  if labels is None:
    lables = np.array([[' '] * cols for _ in range(rows)])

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

HINTON_COLORS = ['white', 'black', 'green', 'blue', 'purple', 'pink']
DIGIT_COLORS = ['black', 'white', 'white', 'white', 'white']

def get_color(place):
  """Color based on place of label in frequency list."""
  return HINTON_COLORS[min(place, len(HINTON_COLORS) - 1)]

def grid_picture(softs, attack_col, attack_row):
  """Hinton diagram of predictions.
  """
  # Get labels
  rows, cols, num_labels = softs.shape
  labels_grid = softs.argmax(axis=2)
  assert labels_grid.ndim == 2

  # Get labels frequency list
  counts = np.bincount(labels_grid.flat)
  non_zero = counts[counts>0].size
  total = counts.sum()
  lab_freqs = np.rec.array(
    np.zeros((non_zero,), dtype=[('lab','int8'), ('freq', 'float16')]))
  for i in range(non_zero):
    top = counts.argmax()
    lab_freqs[i] = top, counts[top]/total
    counts[top] = 0
  print('labs by frequency', lab_freqs)
  print('labs', lab_freqs.lab)

  # Create lookup from label to place in frequency, for plotting points
  lab_to_place = np.zeros(num_labels, dtype=np.int8)
  for i, lab in enumerate(lab_freqs.lab):
    lab_to_place[lab] = i

  # Get confidence
  conf_grid = np.amax(softs, axis=2)
  assert conf_grid.ndim == 2

  assert labels_grid.shape == conf_grid.shape

  axi = plt.gca()

  axi.patch.set_facecolor('gray')
  axi.set_aspect('equal', 'box')
  axi.xaxis.set_major_locator(plt.NullLocator())
  axi.yaxis.set_major_locator(plt.NullLocator())

  # Mark networks that obscure attack sticker
  if attack_col is not None:
    col_s, col_e = vote_start_end(attack_col, VOTE_SIZE)
    axi.hlines(y=rows - .3, xmin=col_s - 0.5, xmax=col_e - 0.5, color='red')
    row_s, row_e = vote_start_end(attack_row, VOTE_SIZE)
    axi.vlines(x=cols - .3, ymin=row_s - 0.5, ymax=row_e - 0.5, color='red')

  # Confidence grid
  for (row, col) in np.ndindex(conf_grid.shape):
    lab = labels_grid[row, col]
    con = conf_grid[row, col]
    lab_place = lab_to_place[lab]
    #print('lab {}, con {}, place {}'.format(lab, con, lab_place))
    color = get_color(lab_place)
    size = np.sqrt(con)
    rect = plt.Rectangle([col - size / 2, row - size / 2], size, size,
                         facecolor=color, edgecolor=color)
    axi.add_patch(rect)

  # Legend for confidence grid
  axi.text(-0.5, -0.7, 'Prediction and confidence:', color='white')

  # Legend for label frequency
  axi.text(-0.5, rows + .6, 'Prediction label and frequency:', color='white')

  # Label frequency and colors
  for place, (lab, freq) in enumerate(lab_freqs[:5]):
    color = get_color(place)
    dig_color = DIGIT_COLORS[place]
    pnt = [place * 4.5 - 0.5, rows + 0.9]
    rect = plt.Rectangle(pnt, 1, 1, facecolor=color, edgecolor=color)
    axi.add_patch(rect)
    axi.text(pnt[0] + 0.2, pnt[1] + 0.8, '{}'.format(lab), color=dig_color)
    axi.text(pnt[0] + 1.2, pnt[1] + 0.8,
             '{:.2f}'.format(freq).lstrip('0'), color='white')


  axi.autoscale_view()
  axi.invert_yaxis()
  plt.show()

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
  odds = maxes > 0.25
  odd_ims = soft[odds]
  print('odd images shape', soft[odds].shape)

  # If pred has attacks, load their info
  print(soft_data.files)
  attacks = None
  if 'attack0' in soft_data.files:
    attacks = soft_data['attack0'].view(np.recarray)
    attacks = attacks[odds]

  col, row, target = None, None, None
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
      col, row, target = attacks[i].col, attacks[i].row, attacks[i].target

    # Predicts
    print('Predictions')
    labels = soft_.argmax(axis=2)
    labels = np.array([[str(l) for l in r] for r in labels])
    print_in_grid(np.amax(soft_, axis=2), labels, col, row)

    # Show some pictures
    if i < 5:
      grid_picture(soft_, col, row)

    # Cross full
    print('Cross vs full')
    labels = np.array([[' '] * cols for _ in range(rows)])
    print_in_grid(cross_full, labels, col, row)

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
