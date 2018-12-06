## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Create and save graphical display of prediction grid of one image.

Hinton diagram showing grid of labels and confidences,
  plus frequencies of labels.

Optional overlay of metric grid and attack sticker location.

A handy abuse of Hinton diagrams.

# Matplotlib

Wants to plot things from their centers.
 We want our predict squares to be 1 x 1. so their centers wind up at (.5, .5)
 https://matplotlib.org/tutorials/intermediate/imshow_extent.html

Rectangle plots based on lower left

coordinates:
    -1
  -1 0 1 2 ...
     1
     2

Colors: 'r', 'g', 'b', ... '0.0'=black, '1.0'=white

# Layout

We are given grid_soft. Its size is: img_size - occlude_size + 1

(0,0) is middle of top left prediction.

Each prediction has size 1x1, centered on coordinate for its grid location.

Grid edges are:
  left: -0.5   right:  grid_size - 0.5
  top: -0.5    bottom: grid_size - 0.5

Plot has small MARG edge around grid.
So plot edges are a bit past grid edges.

So graphic size should be col x row in size.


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

from functools import wraps
import math
import os.path

import matplotlib as mpl
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from config import vote_start_end

# Perceptually uniform color map
CM = plt.get_cmap('magma', 100)
#HINTON_COLORS = [CM(0.0), CM(0.2), CM(0.4), CM(0.6), CM(0.8), CM(1.0)]
#HINTON_COLORS = [CM(0.0), CM(1.0), CM(0.8), CM(0.6), CM(0.4), CM(0.32)]
# Use black as not-care, then white as biggest minority, then darker minor tail
HINTON_COLORS = [CM(0.0), CM(1.0), CM(0.85), CM(0.70), CM(0.55), CM(0.40)]

DIGIT_COLORS = ['white', 'black', 'black', 'white', 'white', 'white']
TRUE_BACKGROUND = '0.42'  # shade darker

# Layout
MARG = 0.2  # Extra gray margin around data/labels
INDENT = 0.2  # Indent for prediction labels row

DEBUG = True

###
# Decorators
def _debug_get_lab_freq(debug):
  """Decorator logs I/O. `@debug_build(DEBUG)`"""
  def decorator(func):
    @wraps(func)
    def wrapped_func(*args, **kwargs):
      if debug:
        print('\nGrid argmax:\n' +
              np.array2string(args[0], max_line_width=300, threshold=5000))
      ret = func(*args, **kwargs)
      if debug:
        assert math.isclose(1, ret.freq.sum(), rel_tol=0.0001), ret[:, 1].sum()
        print('labs and freqs:\n', np.array2string(ret, max_line_width=300))
      return ret
    return wrapped_func
  return decorator

###
# Functions
def _color(place):
  """Color based on place of label in frequency list."""
  return HINTON_COLORS[min(place, len(HINTON_COLORS) - 1)]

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

def _mark_attack_in_grid(axi, attack_row: int, attack_col: int, grid_size: int,
                         vote_size: int, patch_size: int) -> None:
  """Mark where attack sticker is fully obscured or fully visible."""
  # pylint: disable=too-many-arguments, too-many-locals
  if DEBUG:
    print('hinton: mark attack: row {row}, col {col}\n '
          ' size: grid {grid}, vote {vote}, patch {patch}'.format(
            row=attack_row, col=attack_col,
            grid=grid_size, vote=vote_size, patch=patch_size))

  last_rowcol = grid_size - 1
  mpl.rcParams['hatch.linewidth'] = 0.6

  # Mark networks that obscure attack sticker
  row_s, _row_e = vote_start_end(attack_row, vote_size)
  col_s, _col_e = vote_start_end(attack_col, vote_size)
  axi.add_patch(plt.Rectangle([col_s - 0.5, row_s - 0.5], vote_size, vote_size,
                              color='g', fill=False, hatch='///',
                              linewidth=0))

  # Mark networks that see full attack sticker
  first_partial_left = max(0, col_s - patch_size + 1)
  width_left_full = first_partial_left - 0
  axi.add_patch(plt.Rectangle([-0.5, -0.5], width_left_full, grid_size,
                              color='r', fill=False, hatch='\\\\\\',
                              linewidth=0))
  first_partial_top = max(0, row_s - patch_size + 1)
  width_top_full = first_partial_top - 0
  axi.add_patch(plt.Rectangle([-0.5, -0.5], grid_size, width_top_full,
                              color='r', fill=False, hatch='\\\\\\',
                              linewidth=0))
  last_partial_right = min(last_rowcol,
                           col_s + (vote_size - 1) + patch_size - 1)
  width_right_full = last_rowcol - last_partial_right
  axi.add_patch(plt.Rectangle(
    [last_partial_right + 0.5, -0.5], width_right_full, grid_size,
    color='r', fill=False, hatch='\\\\\\',
    linewidth=0))
  last_partial_bottom = min(last_rowcol,
                            row_s + (vote_size - 1) + patch_size - 1)
  width_bottom_full = last_rowcol - last_partial_bottom
  axi.add_patch(plt.Rectangle(
    [-0.5, last_partial_bottom + 0.5], grid_size, width_bottom_full,
    color='r', fill=False, hatch='\\\\\\',
    linewidth=0))


@_debug_get_lab_freq(DEBUG)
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

def _make_prediction_grid(axi,
                          argmax_grid: np.ndarray,
                          conf_grid: np.ndarray,
                          lab2grid_color: np.ndarray,#lookup array lab->place
                          metric_grid: np.ndarray) -> None: # use: grid_picture
  """Plot array of confidences."""
  for (row, col) in np.ndindex(conf_grid.shape):
    lab, con = argmax_grid[row, col], conf_grid[row, col]
    lab_place = lab2grid_color[lab]
    #print('lab {}, con {}, place {}'.format(lab, con, lab_place))
    color = _color(lab_place)
    size = np.sqrt(con)
    rect = plt.Rectangle([col - size / 2, row - size / 2],
                         size, size, color=color,
                         linewidth=0.001,# using 0 creates gaps between squares
                         zorder=2,
                         alpha=.5)
    axi.add_patch(rect)
    if False: #metric_grid is not None:
      met = metric_grid[row, col]
      if met != 0:
        arrow = patches.FancyArrow(col, row, met/10, 0, width=0.05,
                                   head_width=0, head_length=0, color='orange')
        axi.add_patch(arrow)

def _show_foot_header(axi, row) -> int:
  """Show header for footer."""
  row += 1.5  # used as baseline
  axi.text(-0.5, row, 'Prediction labels and frequencies:', color='white',
           fontsize=7)
  return row

def _show_key(axi, row, lab_freqs) -> int: # use: grid_picture
  """Show key of label colors and frequencies."""
  row += .5  # row is used as baseline
  spacing = 7.5
  for place, (lab, freq) in enumerate(lab_freqs[:5]):
    color, dig_color = _color(place), DIGIT_COLORS[place]
    loc = [INDENT + place * spacing - 0.5, row]
    axi.text(loc[0], loc[1], '{}'.format(lab),
             color=dig_color, va='top', fontsize=7,
             bbox=dict(facecolor=color, edgecolor=color, pad=0))
    axi.text(loc[0] + 2.6, loc[1], # label might have been 2 digits
             '{:.2f}'.format(freq).lstrip('0'), color='white', va='top',
             fontsize=7, )
  return row

def _show_soft_max(axi, row, soft_max, lab2grid_color, msg) -> int:
  """Show all_pixel label(s) with conf in diagram footer."""
  row += 2.4 # row is used as baseline
  axi.text(-0.5, row, msg, color='white', va='center', fontsize=7)
  col_free = 11

  soft_max = soft_max.copy()
  for i in range(4):
    # Label and confidence
    lab, con = np.argmax(soft_max), np.max(soft_max)
    print(i, lab, con, flush=True)
    if con < .1: break
    # Colors
    lab_place = lab2grid_color[lab]
    print('lab_place', lab_place, flush=True)
    color, dig_color = _color(lab_place), DIGIT_COLORS[lab_place]
    # Location
    x = col_free + 0.5 + i
    size = np.sqrt(con)
    # Put box and full label
    axi.add_patch(plt.Rectangle([x - size / 2, row - size / 2],
                                size, size, color=color,
                                linewidth=0.001,))#0 leaves gaps between squares
    axi.text(x, row, '{}'.format(lab), color=dig_color,
             va='center', ha='center', fontsize=7)
    soft_max[lab] = 0
  return row

def _show_truth_line(axi, row, data, lab2grid_color) -> int:
  """Show true, target, visibility key."""
  row += 1.6 # row is used as baseline
  size = 1

  x_free = -0.5

  # True
  lab_place = lab2grid_color[data.trueLab]
  color, dig_color = _color(lab_place), DIGIT_COLORS[lab_place]
  # Label and box
  axi.text(x_free, row, 'True:', color='white', va='center', fontsize=7)
  x_free += 5.5

  axi.add_patch(plt.Rectangle([x_free - size / 2, row - size / 2],
                              size, size, color=color,
                              linewidth=0.001))
  axi.text(x_free, row, '{}'.format(data.trueLab),
           color=dig_color, va='center', ha='center', fontsize=7)
  x_free += 2

  if hasattr(data, 'target'):
    # Target
    lab_place = lab2grid_color[data.target]
    color, dig_color = _color(lab_place), DIGIT_COLORS[lab_place]
    axi.text(x_free, row, 'Target:', color='white', va='center', fontsize=7)
    x_free += 6.5

    axi.add_patch(plt.Rectangle([x_free - size / 2, row - size / 2],
                              size, size, color=color,
                              linewidth=0.001))
    axi.text(x_free, row, '{}'.format(data.target),
           color=dig_color, va='center', ha='center', fontsize=7)
    x_free += 3

    # Visibility key
    axi.text(x_free, row, 'Occluded, Visible', color='white',
             va='center', fontsize=7)
    axi.add_patch(plt.Rectangle([x_free, row - 0.7], 7.5, 1.2,
                                color='g', fill=False, hatch='////',
                                linewidth=0, zorder=99))
    x_free += 8.5
    axi.add_patch(plt.Rectangle([x_free, row - 0.7], 5, 1.2,
                                color='r', fill=False, hatch='\\\\\\\\',
                                linewidth=0))
    x_free += 6

  return row

def _show_bottom_background(axi, col, row) -> None:
  """Show Bottom background, to show data algorithm neither know nor produce."""
  row += 1.6 - .7
  axi.add_patch(plt.Rectangle([-0.5 + -MARG, row],
                              col + MARG * 2, 1.0 + MARG,
                              color=TRUE_BACKGROUND,
                              linewidth=0.001))

def _show_image(axi, img, offset_col, offset_row) -> None:
  """Show image on axes with image top left pixel centered at offset_col/row."""
  # using imshow gives very imprecise positioning. So we add each pixel.
  img = img + 0.5

  #def add_pixel(coord):  map not work... why?
  #  return axi.add_patch(plt.Rectangle(
  #    (coord[0] + offset_col, coord[1] + offset_row), 1, 1,
  #    color=img[row, col], linewidth=0.001, zorder=-1))
  #return map(add_pixel, np.ndindex(img.shape[:2]))

  for (row, col) in np.ndindex(img.shape[:2]):
    axi.add_patch(plt.Rectangle([offset_col + col, offset_row + row], 1, 1,
                                color=img[row, col],
                                linewidth=0.001,
                                zorder=-1))

def _draw_hinton(axi, data,
                 rows, cols,
                 all_softmax,
                 argmax_grid, conf_grid,
                 lab_freqs, lab2grid_color,
                 metric_grid,
                 vote_size):
  """Draw hinton and extra components on axes"""


  #_debug_boxes(axi)

  # Title for predictions and confidences grid
  axi.text(-0.5, -0.7, r'Occluded predictions and confidences:',
           color='white', fontsize=7)

  # Prediction and confidence grid
  _make_prediction_grid(axi, argmax_grid, conf_grid, lab2grid_color,
                        metric_grid)

  # Mark where sticker obscured or visible, if attack,
  if hasattr(data, 'target'):
    _mark_attack_in_grid(axi, data.row, data.col, rows, vote_size, data.patch)

  row_free = rows - 0.5
  _debug_dot(axi, -0.5, row_free, 'r')

  # Footer Title
  row_free = _show_foot_header(axi, row_free)
  _debug_dot(axi, -0.5, row_free, 'g')

  # Label frequency and colors
  row_free = _show_key(axi, row_free, lab_freqs)
  _debug_dot(axi, -0.5, row_free, 'b')
  row_free += .2

  # All_pixel prediction
  row_free = _show_soft_max(axi, row_free, all_softmax,
                            lab2grid_color, 'All pixel:')

  # Occlude trained prediction
  axi.text(15, row_free, r'Occlude trained:', color='white', fontsize=7)
  _debug_dot(axi, -0.5, row_free, 'r')

  # True label
  row_free = _show_truth_line(axi, row_free, data, lab2grid_color)
  _debug_dot(axi, -0.5, row_free, 'g')

  return row_free

def grid_picture(data, # data record
                 # with: id, trueLab, image
                 #       [track]
                 #       [target, size, row, col]

                 all_softmax: np.ndarray, # all_pixel: shape (num_labels,)
                 # for top argmax's and confidences
                 grid_softmax: np.ndarray, # shape (rows, cols, num_labels)
                 # for argmax and confidence at each position

                 report_str: str, # used to create second page of pdf
                 outdir: str,
                 img: np.ndarray,

                 metric_vals: int,  # for sorting/label

                 vote_size: int = None,  # for attack spot

                 metric_grid: np.ndarray=None,#int in [0, 5],shape(rows, cols)
                 occlude: int = 12,
                 ):
  """Save Hinton diagram of predictions.

  grid_soft: prediction and confidence at each location.
  metric: quantized metric to display at each or most locations, 0 = no display
  """
  # pylint: disable=too-many-arguments, too-many-locals

  # Log all pixel soft max
  print('All pixel soft_max():\n  n:        {}\n  softmax: {}'.format(
    np.array2string(np.arange(all_softmax.size), separator='   ',
                    max_line_width=250),
    np.array2string(all_softmax, precision=2, max_line_width=250,
                    suppress_small=True, floatmode='fixed')),
        flush=True)

  # Get grid shape, argmax and confidence grids
  rows, cols, num_labels = grid_softmax.shape
  argmax_grid = grid_softmax.argmax(axis=2)
  conf_grid = np.amax(grid_softmax, axis=2)
  assert argmax_grid.ndim == 2
  assert argmax_grid.shape == conf_grid.shape

  # Get labels frequency list
  lab_freqs = _get_lab_freq(argmax_grid)

  # Create mapping from label to place colors, for plot
  max_color_idx = len(HINTON_COLORS) - 1
  lab2grid_color = np.full(num_labels, max_color_idx, dtype=np.int8)
  lab2grid_color[lab_freqs.lab] = np.minimum(np.arange(lab_freqs.size),
                                             max_color_idx)
  _debug_print_lab2grid_color_mapping(lab2grid_color)

  # Use Latex, in final version
  # mpl.verbose.level = 'debug-annoying'
  # plt.rc('text', usetex=True)
  # plt.rc('font', family='serif')

  # Axes setup
  # Three sub parts of plot
  axi = plt.gca()
  #ax1 = plt.subplot(131)
  #ax2 = plt.subplot(132)
  #ax3 = plt.subplot(133)

  # Setup axes
  #for axi in [ax1, ax2, ax3]:
  _setup_plot_axes(axi)
  _remove_axes_lines(axi)

  if False:  # Hinton by itself
    row_free = _draw_hinton(ax1, data,
                            rows, cols,
                            all_softmax,
                            argmax_grid, conf_grid,
                            lab_freqs, lab2grid_color,
                            metric_grid,
                            vote_size)

  # Hinton over image
  row_free = _draw_hinton(axi, data,
                          rows, cols,
                          all_softmax,
                          argmax_grid, conf_grid,
                          lab_freqs, lab2grid_color,
                          metric_grid,
                          vote_size)
  _show_image(axi, img, - occlude / 2, -6)

  # Image by itself (right edge is at (cols - 0.5 +
  _show_image(axi, img, (cols - 1 + occlude / 2) + 2, -6)

  # Set Hinton plot size
  #axi.set_xlim(left=-0.5 -MARG, right=cols + 0.5 + MARG)
  #axi.set_ylim(top=-2.5, bottom=row_free + 1)

  #for axi in [ax2, ax3]:
  #axi.autoscale_view()
  print('auto view lims', axi.viewLim)
  axi.set_xlim(left=-0.5 - 6 + -MARG,
               right=(cols - 1 + occlude / 2) + 2 + (cols + occlude))
  axi.set_ylim(top=-2.5 - 6, bottom=row_free + 1)
  print('auto view lims', axi.viewLim)

  plt.draw()


  # Save image and add to html
  save_fmt = 'unan{unan:4.2f}_2nd{second:6.4f}_num{img_id:}.{fmt}'

  svg_name = save_fmt.format(
    unan=metric_vals[3], second=metric_vals[1], img_id=data.id, fmt='png')
  plt.savefig(os.path.join(outdir, svg_name),
              bbox_inches='tight', pad_inches=0, dpi=900)
  with open(os.path.join(outdir, 'include.html'), 'a') as out:
    out.write(
      '<p>{}'.format(svg_name) +
      '<img src="{}" width="700">'.format(svg_name) +
      '</p>\n')

  # PDF
  with PdfPages(
      os.path.join(outdir, save_fmt.format(
        unan=metric_vals[3], second=metric_vals[1], img_id=data.id, fmt='pdf')
      )) as pdf:

    # Save hinton diagram
    pdf.savefig(bbox_inches='tight', pad_inches=0, dpi=900)
    plt.clf()

    # Create log page, write log, save
    axi = plt.gca()
    _remove_axes_lines(axi)
    plt.text(0, 1, report_str)
    pdf.savefig(bbox_inches='tight', pad_inches=0, dpi=900)
    plt.clf()


###
# Debug helpers

def _debug_print_lab2grid_color_mapping(lab2grid_color) -> None:
  """Print used labs with freqs, row of 1..n, and lab2grid_color."""
  print('Label to grid freqency mapping:\n'
        '  labs:       {}\n'
        '  grid_place: {}'.format(
    np.array2string(np.arange(lab2grid_color.size), separator='   ',
                    max_line_width=250),
    np.array2string(lab2grid_color, separator='    ', max_line_width=250)),
    flush=True)

def _debug_dot(axi, col, row, color) -> None:
  """Show a dot for debug."""
  return
  axi.add_patch(plt.Rectangle([col, row], 0.1, 0.1, color=color,
                              linewidth=0.001,))# using 0 creates gaps
  print('row: ', row)

def _debug_boxes(axi):
  """Print some tiny boxes to mark coordinates."""
  def c2ll(col, row, size):
    """Center to lower left position."""
    return [col - size / 2, row + size / 2]
  col, row = -0.5, -0.5
  size = .05
  gtsrb = 48
  occlude = 12
  grid_size = gtsrb - occlude + 1

  # Diagonal and edges
  axi.add_patch(plt.Rectangle(c2ll(col, row, size), size, size, color='r'))
  for i in range(-6, grid_size - 1 + 6 + 1):
    axi.add_patch(plt.Rectangle(c2ll(i, i, size), size, size, color='r'))
    axi.add_patch(plt.Rectangle(c2ll(-6, i, size), size, size, color='g'))
    axi.add_patch(plt.Rectangle(c2ll(i, -6, size), size, size, color='b'))

  axi.add_patch(plt.Rectangle(c2ll(0, 3, size), size, size, color='b'))
  axi.add_patch(plt.Rectangle(c2ll(grid_size - 0.5, grid_size - 0.5, size),
                              size, size, color='g'))
  axi.add_patch(plt.Rectangle(
    c2ll(grid_size - 1 + 6, grid_size - 1 + 6, size),
    size, size, color='g'))


  size = .25
  axi.add_patch(plt.Rectangle(c2ll(1.00, 1.00, size), size, size, color='b'))
  axi.add_patch(plt.Rectangle(c2ll(1.20, 1.20, size), size, size, color='b'))
  axi.add_patch(plt.Rectangle(c2ll(1.25, 1.25, size), size, size, color='b'))
  axi.add_patch(plt.Rectangle(c2ll(1.30, 1.30, size), size, size, color='b'))
  axi.add_patch(plt.Rectangle(c2ll(1.50, 1.50, size), size, size, color='b'))
  axi.add_patch(plt.Rectangle(c2ll(1.75, 1.75, size), size, size, color='b'))
  axi.add_patch(plt.Rectangle(c2ll(2.00, 2.00, size), size, size, color='b'))

  axi.add_patch(plt.Rectangle(c2ll(1.25, 1.25, size), size, size, color='b',
                              edgecolor='None'))
  axi.add_patch(plt.Rectangle(c2ll(-3, 3.6, size), size, size, color='b',
                              edgecolor='red'))
  axi.add_patch(plt.Rectangle(c2ll(-3, 3.9, size), size, size, color='b',
                              edgecolor='red', capstyle='butt'))
