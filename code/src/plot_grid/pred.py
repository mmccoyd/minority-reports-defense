## Copyright (C) 2017-2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Prediciton grid plot."""

from io import StringIO
from typing import Tuple

import numpy as np
import matplotlib.pyplot as plt

from .base import Base
from .base import _get_lab_freq, _get_lab2grid_color, _color
from .base import FON_SZ, MARG, INDENT, DIGIT_COLORS

class Pred(Base):
  """Plot prediction grid."""

  header = 'Prediction and confidence:'
  save_fmt = 'img{img_id:}_pred.{fmt}'

  def __init__(self, rows_cols_labels: Tuple):
    """Pass args to parent."""
    rows, cols, labels = rows_cols_labels
    super(Pred, self).__init__((rows, cols), labels)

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

  def tostr(self,
            pred_grid: np.ndarray,
            attack_row: int = None, attack_col: int = None,
            vote_size: int = 3) -> str:
    """Grid of argmax w/ conf as string. If attack, add line/space around it."""
    # Parse input
    rows, cols = pred_grid.shape[:2]
    labels = pred_grid.argmax(axis=2)
    confs = np.amax(pred_grid, axis=2)

    # Print in grid, with space around any attack patch
    buf = StringIO()
    for row in range(rows):
      if attack_row and row in vote_start_end(attack_row, vote_size):
        buf.write('\n')
      for col in range(cols):
        if attack_col and col in vote_start_end(attack_col, vote_size):
          buf.write('  ')
        buf.write(f'{labels[row, col]: >2} {confs[row, col]: 3.2f} ')
      buf.write('\n')
    return buf.getvalue()


  def draw(self, pred_grid: np.ndarray):
    """Grid of argmax w/ conf as plot."""
    argmax_grid = pred_grid.argmax(axis=2)
    conf_grid = np.amax(pred_grid, axis=2)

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

  def _make_prediction_grid(self,
                            argmax_grid: np.ndarray,
                            conf_grid: np.ndarray,
                            lab2grid_color: np.ndarray,#lookup array lab->place
                            metric_grid: np.ndarray,
                            ) -> None: #use: grid_picture
    """Plot array of confidences. """
    for (row, col) in np.ndindex(conf_grid.shape):
      # Extract info
      lab, con = argmax_grid[row, col], conf_grid[row, col]
      lab_place = lab2grid_color[lab]
      color = _color(lab_place)

      # Set spot shape and size
      if self.show_like_hinton:
        size = np.sqrt(con)
        start_x, start_y = col - size / 2, row - size / 2
        width, height = size, size
      else:
        start_x, start_y = col - 0.5, row + 0.5 - con
        width, height = 1, con

      # Add spot
      rect = plt.Rectangle([start_x, start_y],
                           width, height, color=color,
                           linewidth=0.001,# if 0 creates gaps between squares
                           zorder=2,
                           alpha=1)
      self.axi.add_patch(rect)
      if False: #metric_grid is not None:
        met = metric_grid[row, col]
        if met != 0:
          arrow = patches.FancyArrow(col, row, met/10, 0, width=0.05,
                                     head_width=0, head_length=0,
                                     color='orange')
          self.axi.add_patch(arrow)
    self.row_end += self.rows

  def save(self, outdir: str, img_id: int):
    """Save plot to file. With img_id."""
    name = self.save_fmt.format(img_id=img_id, fmt='png')
    super(Pred, self).save(outdir, name)
