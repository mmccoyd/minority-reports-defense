## prediction.py - Make Hinton diagram of prediction labels, confidences, freqs
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Save Hinton diagram showing grid of labels and confidences,
  plus frequencies of labels.
"""
import os.path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from config import vote_start_end

HINTON_COLORS = ['white', 'black', 'green', 'blue', 'purple', 'pink']
DIGIT_COLORS = ['black', 'white', 'white', 'white', 'white']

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
                          lab_to_place: np.ndarray) -> None: # use: grid_picture
  """Plot array of confidences."""
  for (row, col) in np.ndindex(conf_grid.shape):
    lab = labels_grid[row, col]
    con = conf_grid[row, col]
    lab_place = lab_to_place[lab]
    #print('lab {}, con {}, place {}'.format(lab, con, lab_place))
    color = _get_color(lab_place)
    size = np.sqrt(con)
    rect = plt.Rectangle([col - size / 2, row - size / 2], size, size,
                         facecolor=color,
                         linestyle=None,
                         linewidth=0, # no extra edge width changing the size
                        )
    axi.add_patch(rect)

def _show_key(axi, rows_in_grid, lab_freqs) -> None: # use: grid_picture
  """Show key of label colors and frequencies."""
  for place, (lab, freq) in enumerate(lab_freqs[:5]):
    color = _get_color(place)
    dig_color = DIGIT_COLORS[place]
    pnt = [place * 4.5 - 0.5, rows_in_grid + 0.9]
    rect = plt.Rectangle(pnt, 1, 1, facecolor=color, edgecolor=color)
    axi.add_patch(rect)
    axi.text(pnt[0] + 0.2, pnt[1] + 0.8, '{}'.format(lab), color=dig_color)
    axi.text(pnt[0] + 1.2, pnt[1] + 0.8,
             '{:.2f}'.format(freq).lstrip('0'), color='white')

def grid_picture(softs, max_cross, outdir: str,
                 attack_col: int = None, attack_row: int = None,
                 vote_size: int = None, sticker_size: int = None):
  """Save Hinton diagram of predictions."""
  # pylint: disable=too-many-arguments, too-many-locals
  # Get labels
  rows, _, num_labels = softs.shape
  labels_grid = softs.argmax(axis=2)
  assert labels_grid.ndim == 2

  # Get labels frequency list
  lab_freqs = _get_lab_freq(labels_grid)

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
  axi.invert_yaxis()

  # Make confidence grid
  _make_confidence_grid(axi, conf_grid, labels_grid, lab_to_place)

  # If attack, mark where sticker obscured or visible
  if attack_col is not None:
    _mark_attack_in_grid(axi, attack_row, attack_col,
                         rows, vote_size, sticker_size)

  # Legend for confidence grid
  axi.text(-0.5, -0.7, 'Prediction and confidence:', color='white')

  # Legend for label frequency
  axi.text(-0.5, rows + .6, 'Prediction label and frequency:', color='white')

  # Label frequency and colors
  _show_key(axi, rows, lab_freqs)

  axi.autoscale_view()

  # Save or show
  plt.draw()
  plt.savefig(os.path.join(outdir, 'max{max:4.2f}.pdf'.format(max=max_cross)),
              bbox_inches='tight',
              dpi=900)
  plt.clf()
