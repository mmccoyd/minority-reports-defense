## Copyright (C) 2017-2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Main class of plotting prediction grid."""

import math
import sys

import numpy as np
import matplotlib.pyplot as plt
CM = plt.get_cmap('magma', 100)

HINTON_COLORS = [CM(0.0), CM(1.0), CM(0.85), CM(0.70), CM(0.55), CM(0.40)]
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
  """Core to plot grid. Methods, with args, plot extra data.

  """
  def __init__(self, pred_grid: np.ndarray):
    """Store args."""
    self.pred_grid = pred_grid
    self.rows, self.cols, self.num_labels = pred_grid.shape

    # Axes setup
    self.axi = plt.gca()
    _setup_plot_axes(self.axi)
    _remove_axes_lines(self.axi)


  def draw(self):
    """Draw the Grid based on its preds."""
    argmax_grid = self.pred_grid.argmax(axis=2)
    conf_grid = np.amax(self.pred_grid, axis=2)

    # Get labels frequency list
    lab_freqs = _get_lab_freq(argmax_grid)
    lab2grid_color = _get_lab2grid_color(self.num_labels, lab_freqs)


    self._make_prediction_grid(argmax_grid, conf_grid, lab2grid_color, None)

    # Set Hinton by itself plot size
    self.axi.set_xlim(left=-0.5 -MARG, right=self.cols - 1 + 0.5 + MARG)
    self.axi.set_ylim(top=-2.5, bottom=self.rows + 1) #row_free + 1)


    plt.draw()
    plt.show()

  def _make_prediction_grid(self,
                            argmax_grid: np.ndarray,
                            conf_grid: np.ndarray,
                            lab2grid_color: np.ndarray,#lookup array lab->place
                            metric_grid: np.ndarray) -> None: #use: grid_picture
    """Plot array of confidences."""
    for (row, col) in np.ndindex(conf_grid.shape):
      lab, con = argmax_grid[row, col], conf_grid[row, col]
      lab_place = lab2grid_color[lab]
      #print('lab {}, con {}, place {}'.format(lab, con, lab_place))
      color = _color(lab_place)
      size = np.sqrt(con)
      rect = plt.Rectangle([col - size / 2, row - size / 2],
                           size, size, color=color,
                           linewidth=0.001,#using 0 creates gaps between squares
                           zorder=2,
                           alpha=.5)
      self.axi.add_patch(rect)
      if False: #metric_grid is not None:
        met = metric_grid[row, col]
        if met != 0:
          arrow = patches.FancyArrow(col, row, met/10, 0, width=0.05,
                                     head_width=0, head_length=0,
                                     color='orange')
          self.axi.add_patch(arrow)
