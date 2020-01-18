## Copyright (C) 2017-2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Base class: Sets up how we do grid plots."""

from io import StringIO
import math
import os
import sys
from typing import Tuple

import numpy as np
import matplotlib.pyplot as plt

CM = plt.get_cmap('magma', 100)
HINTON_COLORS = [CM(0.0), CM(1.0), CM(0.85), CM(0.70), CM(0.55), CM(0.40)]
DIGIT_COLORS = ['white', 'black', 'black', 'white', 'white', 'white']
FON_SZ = 10

# Layout
MARG = 0.2  # Extra gray margin around data/labels
INDENT = 0.2  # Indent for prediction labels row

DEBUG = True

########
# Minor axi stuff
def _setup_plot_axes(axi):
  """Invert y, face gray"""
  axi.invert_yaxis()
  axi.patch.set_facecolor('gray')
  axi.set_aspect('equal', 'box') # axis equal size units
  axi.margins(x=0.0, y=0.0)

def _remove_axes_lines(axi):
  """Turn off axis ticks and lines."""
  axi.xaxis.set_major_locator(plt.NullLocator())
  axi.yaxis.set_major_locator(plt.NullLocator())
  for side in ['top', 'right', 'bottom', 'left']:
    axi.spines[side].set_visible(False)

###  Label freq and colors
def _get_lab_freq(argmax_grid) -> np.rec.array:
  """Get sorted record array of used labels with frequency: .lab, .freq"""
  # Get counts for each label, and number > 0
  count_by_lab = np.bincount(argmax_grid.flat)
  num_non_zero = count_by_lab[count_by_lab > 0].size
  # Get total
  total = argmax_grid.shape[0] * argmax_grid.shape[1]
  assert total == count_by_lab.sum()
  # Repeatedly find most common, record its freq, erase its count
  lab_freqs = np.rec.array(np.zeros(
    (num_non_zero,), dtype=[('lab', 'int8'), ('freq', 'float16')]))
  for i in range(num_non_zero):
    top = count_by_lab.argmax()
    lab_freqs[i] = top, count_by_lab[top]/total
    count_by_lab[top] = 0
  return lab_freqs

def _get_lab2grid_color(num_labels, lab_freqs):
  # Create mapping from label to place colors, for plot
  max_color_idx = len(HINTON_COLORS) - 1
  lab2grid_color = np.full(num_labels, max_color_idx, dtype=np.int8)
  lab2grid_color[lab_freqs.lab] = np.minimum(np.arange(lab_freqs.size),
                                             max_color_idx)
  return lab2grid_color

def _color(place):
  """Color based on place of label in frequency list."""
  return HINTON_COLORS[min(place, len(HINTON_COLORS) - 1)]


def tostr(label_grid: np.ndarray,
          conf_grid: np.ndarray,
          attack_row: int = None, attack_col: int = None,
          vote_size: int = 3) -> str:
  """Grid of labels and confidences as string. Add space around any attack."""
  # Parse input
  rows, cols = label_grid.shape[:2]

  # Print in grid
  buf = StringIO()
  for row in range(rows):
    if attack_row and row in vote_start_end(attack_row, vote_size):
      buf.write('\n')
    for col in range(cols):
      if attack_col and col in vote_start_end(attack_col, vote_size):
        buf.write('  ')
      buf.write(f'{label_grid[row, col]: >2} {conf_grid[row, col]: 3.2f} ')
    buf.write('\n')
  return buf.getvalue()


class Base(object):
  """Base class to plot grids."""
  file_fmt = 'png'

  def __init__(self, rows_cols: Tuple,
               num_labels : int = 10,
               out_dir: str = None,
               show_like_hinton = True):
    """Store args.

    Arguments:
    - rows_cols of the data
    - out_dir for saving images
    - Hinton uses squares that aid big picture; false varies rectangle height.

    """
    self.rows, self.cols = rows_cols
    self.num_labels = num_labels
    self.out_dir = out_dir
    self.show_like_hinton = show_like_hinton

    self.reset_figure()

  def _header(self) -> None:
    """Create title header."""
    self.row_start -= 0.2  # move our baseline up a bit
    self.axi.text(-0.5, self.row_start, self.header.format(self),
                  color='white', fontsize=FON_SZ)
    self.row_start -= .8

  def show(self):
    plt.show()

  def save_to_file(self):
    """Save image based on self out_dir, img_id, etc."""
    name = self.save_fmt.format(self)
    plt.savefig(os.path.join(self.out_dir, name),
                bbox_inches='tight', pad_inches=0, dpi=900)

  def reset_figure(self):
    plt.clf()
    # Axes setup
    self.axi = plt.gca()
    _setup_plot_axes(self.axi)
    _remove_axes_lines(self.axi)

    self.row_start = -0.5 # Top most point of any content; after create grid.
    self.row_end = - 0.5


  def __repr__(self):
    rep = f'{self.__class__.__qualname__}\n'
    rep += f'Data rows, cols: ({self.rows}, {self.cols})\n'
    rep += f'Plot size = x: {self.axi.get_xlim()}, y: {self.axi.get_ylim()}\n'
    return rep
