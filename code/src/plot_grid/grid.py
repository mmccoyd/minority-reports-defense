## Copyright (C) 2017-2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Base class: Sets up how we do grid plots."""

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

class Grid(object):
  """Base class to plot grids."""

  def __init__(self, grid_row_col_shape : Tuple, num_labels : int):
    """Store args."""
    self.rows, self.cols = grid_row_col_shape
    self.num_labels = num_labels

    # Axes setup
    self.axi = plt.gca()
    _setup_plot_axes(self.axi)
    _remove_axes_lines(self.axi)

    self.row_start = -0.5 # Top most point of any content; after create grid.
    self.row_end = - 0.5

  def _header(self) -> None:
    """Create title header."""
    self.axi.text(-0.5, self.row_start, self.header,
                  color='white', fontsize=FON_SZ)
    self.row_start -= 1

  def show(self):
    plt.show()

  def save(self, outdir: str, img_id: str):
    """Save image and add to html"""
    #save_fmt = 'unan{unan:4.2f}_2nd{second:6.4f}_num{img_id:}.{fmt}'
    save_fmt = 'img_{img_id:}.{fmt}'

    svg_name = save_fmt.format(
      #unan=metric_vals[3], second=metric_vals[1], img_id=data.id, fmt='png')
      img_id=img_id, fmt='png')
    plt.savefig(os.path.join(outdir, svg_name),
                bbox_inches='tight', pad_inches=0, dpi=900)
    with open(os.path.join(outdir, 'include.html'), 'a') as out:
      out.write(f'<p>{svg_name} <img src="{svg_name}" width="200"></p>\n')

  def clear_figure(self):
    plt.clf()

  def __repr__(self):
    rep = f'{self.__class__.__qualname__}\n'
    rep += f'Data rows, cols: ({self.rows}, {self.cols})\n'
    rep += f'Plot size = x: {self.axi.get_xlim()}, y: {self.axi.get_ylim()}\n'
    return rep
