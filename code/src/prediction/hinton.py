## Copyright (C) 2017 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Create and save graphical display of prediction grid of one image.

Hinton diagram showing grid of labels and confidences,
  plus frequencies of labels.

Optional overlay of metric grid and attack sticker location.

A handy abuse of Hinton diagrams.

Example:
```
prediction.hinton.grid_picture(grid_soft, # np.ndarray (rows, columns, labels)
                               all_pixel_soft, # np.ndarray (labels)
                               true_lab, # int
                               report_str, # string of raw data details
                               outdir, # string
                               max_metric, # int
                               metric_grid,
                               attack_col, vote_size)
```
"""

import os.path

import matplotlib as mpl
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.cm as cmx
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from config import vote_start_end

cm = plt.get_cmap('magma', 100)

# Perceptually uniform color map
#HINTON_COLORS = [cm(0.0), cm(0.2), cm(0.4), cm(0.6), cm(0.8), cm(1.0)]
#HINTON_COLORS = [cm(0.0), cm(1.0), cm(0.8), cm(0.6), cm(0.4), cm(0.32)]
# Use black as not-care, then white as biggest minority, then darker minor tail
HINTON_COLORS = [cm(0.0), cm(1.0), cm(0.85), cm(0.70), cm(0.55), cm(0.40)]
DIGIT_COLORS = ['white', 'black', 'black', 'white', 'white', 'white']
MARG = 0.2  # Extra gray margin around data/labels
INDENT = 0.2  # Indent for prediction labels row

def _get_color(place):
  """Color based on place of label in frequency list."""
  return HINTON_COLORS[min(place, len(HINTON_COLORS) - 1)]

def _mark_attack_in_grid(axi, attack_row: int, attack_col: int, grid_size: int,
                         vote_size: int, sticker_size: int) -> None:
  """Mark where attack sticker is fully obscured or fully visible."""
  # pylint: disable=too-many-arguments, too-many-locals

  last_rowcol = grid_size - 1
  mpl.rcParams['hatch.linewidth'] = 0.6

  # Mark networks that obscure attack sticker
  row_s, _row_e = vote_start_end(attack_row, vote_size)
  col_s, _col_e = vote_start_end(attack_col, vote_size)
  axi.add_patch(plt.Rectangle([col_s - 0.5, row_s - 0.5], vote_size, vote_size,
                              color='g', fill=False, hatch='///',
                              linewidth=0))

  # Mark networks that see full attack sticker
  first_partial_left = max(0, col_s - sticker_size + 1)
  width_left_full = first_partial_left - 0
  axi.add_patch(plt.Rectangle([-0.5, -0.5], width_left_full, grid_size,
                              color='r', fill=False, hatch='\\\\\\',
                              linewidth=0))
  first_partial_top = max(0, row_s - sticker_size + 1)
  width_top_full = first_partial_top - 0
  axi.add_patch(plt.Rectangle([-0.5, -0.5], grid_size, width_top_full,
                              color='r', fill=False, hatch='\\\\\\',
                              linewidth=0))
  last_partial_right = min(last_rowcol,
                           col_s + (vote_size - 1) + sticker_size - 1)
  width_right_full = last_rowcol - last_partial_right
  axi.add_patch(plt.Rectangle(
    [last_partial_right + 0.5, -0.5], width_right_full, grid_size,
    color='r', fill=False, hatch='\\\\\\',
    linewidth=0))
  last_partial_bottom = min(last_rowcol,
                            row_s + (vote_size - 1) + sticker_size - 1)
  width_bottom_full = last_rowcol - last_partial_bottom
  axi.add_patch(plt.Rectangle(
    [-0.5, last_partial_bottom + 0.5], grid_size, width_bottom_full,
    color='r', fill=False, hatch='\\\\\\',
    linewidth=0))

def _get_lab_freq(labels_grid):
  """Get frequency of each label's use."""
  counts = np.bincount(labels_grid.flat)
  non_zero = counts[counts > 0].size
  total = counts.sum()
  lab_freqs = np.rec.array(
    np.zeros((non_zero,), dtype=[('lab', 'int8'), ('freq', 'float16')]))
  for i in range(non_zero):
    top = counts.argmax()
    lab_freqs[i] = top, counts[top]/total
    counts[top] = 0
  print('labs by frequency', lab_freqs)
  print('labs', lab_freqs.lab)
  return lab_freqs

def _make_confidence_grid(axi, conf_grid: np.ndarray,
                          labels_grid: np.ndarray,
                          lab_to_place: np.ndarray, # lookup array lab->place
                          metric_grid: np.ndarray) -> None: # use: grid_picture
  """Plot array of confidences."""
  for (row, col) in np.ndindex(conf_grid.shape):
    lab, con = labels_grid[row, col], conf_grid[row, col]
    lab_place = lab_to_place[lab]
    #print('lab {}, con {}, place {}'.format(lab, con, lab_place))
    color = _get_color(lab_place)
    size = np.sqrt(con)
    rect = plt.Rectangle([col - size / 2, row - size / 2],
                         size, size, color=color,
                         linewidth=0.001,)# using 0 creates gaps between squares
    axi.add_patch(rect)
    if metric_grid is not None:
      met = metric_grid[row, col]
      if met != 0:
        arrow = patches.FancyArrow(col, row, met/10, 0, width=0.05,
                                   head_width=0, head_length=0, color='orange')
        axi.add_patch(arrow)

def _show_key(axi, rows_in_grid, lab_freqs) -> None: # use: grid_picture
  """Show key of label colors and frequencies."""
  for place, (lab, freq) in enumerate(lab_freqs[:5]):
    color, dig_color = _get_color(place), DIGIT_COLORS[place]
    loc = [INDENT + place * 4.5 - 0.5, rows_in_grid + 0.9]
    axi.text(loc[0], loc[1], '{}'.format(lab),
             color=dig_color, va='top',
             bbox=dict(facecolor=color, edgecolor=color, pad=0))
    axi.text(loc[0] + 1.3, loc[1], # label might have been 2 digits
             '{:.2f}'.format(freq).lstrip('0'), color='white', va='top')

def _show_soft_max(axi, y, soft_max, lab_to_place, msg) -> None:
  """Show full image label in diagram footer."""  # TODO: show second highest
  axi.text(-0.5, y, msg, color='white', va='center')
  soft_max = soft_max.copy()
  for i in range(4):
    # Label and confidence
    lab, con = np.argmax(soft_max), np.max(soft_max)
    if con < .1: break
    # Colors
    lab_place = lab_to_place[lab]
    color, dig_color = _get_color(lab_place), DIGIT_COLORS[lab_place]
    # Location
    x = 5.5 + i
    size = np.sqrt(con)
    # Put box and full label
    axi.add_patch(plt.Rectangle([x - size / 2, y - size / 2],
                                size, size, color=color,
                                linewidth=0.001,))#0 leaves gaps between squares
    axi.text(x, y, '{}'.format(lab), color=dig_color, va='center', ha='center')
    soft_max[lab] = 0

def _show_true_label(axi, y, lab, lab_to_place) -> None:
  """Show true label in diagram footer."""
  # Colors
  lab_place = lab_to_place[lab]
  color, dig_color = _get_color(lab_place), DIGIT_COLORS[lab_place]
  # Location
  x = 5.5
  size = 1
  # Put box and true label
  axi.text(-0.5, y, 'True label:', color='white', va='center')
  axi.add_patch(plt.Rectangle([x - size / 2, y - size / 2],
                              size, size, color=color,
                              linewidth=0.001))
  axi.text(x, y, '{}'.format(lab), color=dig_color, va='center', ha='center')

def grid_picture(grid_soft: np.ndarray, # shape (rows, cols, num_labels)
                 all_pixel_soft: np.ndarray, # shape (num_labels,)
                 true_lab: int,
                 report_str: str, # used to create second page of pdf
                 outdir: str,
                 max_metric: int,
                 metric_grid: np.ndarray=None,#int in [0, 5],shape(rows, cols)
                 attack_col: int = None, attack_row: int = None,
                 vote_size: int = None, sticker_size: int = None,
                 img_id: int=0):
  """Save Hinton diagram of predictions.

  grid_soft: prediction and confidence at each location.
  metric: quantized metric to display at each or most locations, 0 = no display
  """

  def remove_axis_lines(axi):
    """Turn off axis ticks and lines."""
    axi.xaxis.set_major_locator(plt.NullLocator())
    axi.yaxis.set_major_locator(plt.NullLocator())
    for side in ['top', 'right', 'bottom', 'left']:
      axi.spines[side].set_visible(False)

  # pylint: disable=too-many-arguments, too-many-locals
  # Get labels
  rows, cols, num_labels = grid_soft.shape
  labels_grid = grid_soft.argmax(axis=2)
  assert labels_grid.ndim == 2

  # Get labels frequency list
  lab_freqs = _get_lab_freq(labels_grid)

  # Create lookup from label to place in frequency, for plotting points
  lab_to_place = np.zeros(num_labels, dtype=np.int8)
  lab_to_place[:] = lab_freqs.size  # default to one place past last used label
  for i, lab in enumerate(lab_freqs.lab):
    lab_to_place[lab] = i

  # Get confidence
  conf_grid = np.amax(grid_soft, axis=2)
  assert conf_grid.ndim == 2

  assert labels_grid.shape == conf_grid.shape

  # Use Latex, in final version
  # mpl.verbose.level = 'debug-annoying'
  # plt.rc('text', usetex=True)
  # plt.rc('font', family='serif')

  axi = plt.gca()

  axi.invert_yaxis()
  axi.patch.set_facecolor('gray')
  axi.set_aspect('equal', 'box') # axis equal size units
  axi.margins(x=0.0, y=0.0)

  # Top background, to keep border there
  axi.add_patch(plt.Rectangle([-0.5 + -MARG, -1.5 + -MARG],
                              cols + 0.4, 1, color='gray',
                              linewidth=0.001))

  remove_axis_lines(axi)

  # Legend for confidence grid
  axi.text(-0.5, -0.7, r'Prediction and confidence:', color='white')

  # Confidence grid
  _make_confidence_grid(axi, conf_grid, labels_grid, lab_to_place, metric_grid)

  # Mark where sticker obscured or visible, if attack,
  if attack_col is not None:
    _mark_attack_in_grid(axi, attack_row, attack_col,
                         rows, vote_size, sticker_size)

  # Label frequency and colors
  axi.text(-0.5, rows + .6, 'Prediction labels and frequencies:', color='white')
  _show_key(axi, rows, lab_freqs)

  # Full image prediction
  _show_soft_max(axi, rows + 3, all_pixel_soft, lab_to_place, 'Full pred.:')

  # Bottom background, to show data algorithm neither know nor produce
  axi.add_patch(plt.Rectangle([-0.5 + -MARG, rows + 3.5],
                              cols + MARG * 2, 1.0 + MARG, color='0.3',
                              linewidth=0.001))
  # True label
  _show_true_label(axi, rows + 4, true_lab, lab_to_place)

  if attack_col is not None:
    axi.text(7, rows + 4, 'Attack: visible, obscured', color='white',
             va='center')
    axi.add_patch(plt.Rectangle([11, rows + 4 - 0.5], 3, 1,
                              color='r', fill=False, hatch='\\\\',
                              linewidth=0))
    axi.add_patch(plt.Rectangle([14, rows + 4 - 0.5], 4, 1,
                              color='g', fill=False, hatch='////',
                              linewidth=0))

  axi.autoscale_view()
  plt.draw()

  with PdfPages(
      os.path.join(outdir,
                   'max{max:4.2f}_num{img_id:}.pdf'.format(
                     max=max_metric, img_id=img_id))
      ) as pdf:

    # Save hinton diagram
    pdf.savefig(bbox_inches='tight', pad_inches=0, dpi=900)
    plt.clf()

    # Create log page, write log, save
    axi = plt.gca()
    remove_axis_lines(axi)
    plt.text(0, 1, report_str)
    pdf.savefig(bbox_inches='tight', pad_inches=0, dpi=900)
    plt.clf()
