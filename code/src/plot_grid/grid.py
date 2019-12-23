## Copyright (C) 2017-2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Main class of plotting prediction grid."""

import math
import os
import sys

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

    self.row_start = -0.5 # Top most point of any content; after create grid.
    self.row_end = self.rows - 0.5

  def _header(self) -> None:
    """Create title header."""
    self.axi.text(-0.5, self.row_start, 'Prediction and confidence:',
                  color='white', fontsize=FON_SZ)
    self.row_start -= 1

  def _foot_header(self) -> None:
    """Show header for footer."""
    self.row_end += 1.5  # used as baseline
    self.axi.text(-0.5, self.row_end, 'Prediction labels and frequencies:',
                  color='white', fontsize=FON_SZ)

  def _show_key(self, lab_freqs) -> None: # use: grid_picture
    """Show key of label colors and frequencies."""
    base_spacing = 3.5 # label -> label
    inner_space = 1.2  # label -> freq
    for place, (lab, freq) in enumerate(lab_freqs[:5]):
      color, dig_color = _color(place), DIGIT_COLORS[place]
      loc = [INDENT + place * base_spacing - 0.5, self.row_end]
      self.axi.text(loc[0], loc[1], '{}'.format(lab),
                    color=dig_color, va='top', fontsize=FON_SZ,
                    bbox=dict(facecolor=color, edgecolor=color, pad=0))
      self.axi.text(loc[0] + inner_space, loc[1], # TODO label might be 2 digits
                    '{:.2f}'.format(freq).lstrip('0'), color='white', va='top',
                    fontsize=FON_SZ, )
    self.row_end += 1

  def draw(self):
    """Draw the Grid based on its preds."""
    argmax_grid = self.pred_grid.argmax(axis=2)
    conf_grid = np.amax(self.pred_grid, axis=2)

    # Get labels frequency list
    lab_freqs = _get_lab_freq(argmax_grid)
    lab2grid_color = _get_lab2grid_color(self.num_labels, lab_freqs)

    self._make_prediction_grid(argmax_grid, conf_grid, lab2grid_color, None)

    self._header()
    self._foot_header()
    self._show_key(lab_freqs)

    # Set plot size  TODO cleanup
    self.axi.set_xlim(left=-0.5 -MARG, right=self.cols - 1 + 0.5 + MARG)
    self.axi.set_ylim(top=self.row_start - MARG, bottom=self.row_end + MARG)


    plt.draw()

  def shou(self):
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
