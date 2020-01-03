## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Vote (soft) grid plot."""

from io import StringIO
import sys
from typing import Tuple

import numpy as np
import matplotlib.pyplot as plt

from .base import Base
from .base import _get_lab_freq, _get_lab2grid_color, _color
from .base import FON_SZ, MARG, INDENT, DIGIT_COLORS

class VoteSoft(Base):
  """Plot vote grid."""
  _window_offset = 1 # how much window center is in. -1 for 3x3 window.

  header = 'Unanimous votes:'
  save_fmt = 'img{img_id}_vote_soft.{fmt}'

  def __init__(self, rows_cols_labels: Tuple):
    """Pass args to parent."""
    rows, cols, labels = rows_cols_labels
    super(VoteSoft, self).__init__((rows, cols), labels)

  def tostr(self,
            vote_grid: np.ndarray,
            conf_sum_grid: np.ndarray) -> str:
    """Grid of argmax w/ conf as string. If attack, add line/space around it."""
    # Parse input
    rows, cols = vote_grid.shape[:2]

    # Print in grid
    buf = StringIO()
    for row in range(rows):
      for col in range(cols):
        buf.write(f'{vote_grid[row, col]: >2} {conf_sum_grid[row, col]: 3.2f} ')
      buf.write('\n')
    return buf.getvalue()


  def draw_batch(self, pred_grid: np.ndarray, vote_grid: np.ndarray,
                 conf_grid: np.ndarray, plots_dir: str):
    """Draw each in batch, for range of dissents.

    Args: conf_grid is sum of conf within window. Likely 0..9."""
    num_imgs = pred_grid.shape[0]
    for img_num in range(num_imgs):
      print(self.tostr(vote_grid[img_num], conf_grid[img_num]), file=sys.stderr)
      self.draw(pred_grid[img_num], vote_grid[img_num], conf_grid[img_num])
      self.save(plots_dir, img_num)
      self.reset_figure()

  def draw(self, pred_grid: np.ndarray, vote_grid: np.ndarray,
           conf_sum_grid: np.ndarray):
    """Draw vote soft grid, in colors for pred_grid."""

    # Get labels frequency list
    argmax_grid = pred_grid.argmax(axis=2)
    lab_freqs = _get_lab_freq(argmax_grid)
    lab2grid_color = _get_lab2grid_color(self.num_labels, lab_freqs)

    # Plot
    self._make_soft_vote_grid(vote_grid, conf_sum_grid / 9, lab2grid_color)
    self._header()

    # Set plot size
    self.axi.set_xlim(
      left=-0.5 -MARG,
      right=self.cols - 1 + 0.5 + (self._window_offset * 2) + MARG)
    self.axi.set_ylim(
      top=self.row_start - MARG,
      bottom=self.row_end + MARG)

    plt.draw()

  def _make_soft_vote_grid(self,
                           vote_grid: np.ndarray,
                           conf_grid: np.ndarray,
                           lab2grid_color: np.ndarray,#lookup array lab->place
                           ) -> None: #use: grid_picture
    """Plot array of confidences."""
    for (row, col) in np.ndindex(conf_grid.shape):
      # Extract info
      lab, con = vote_grid[row, col], conf_grid[row, col]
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

      start_x += self._window_offset
      start_y += self._window_offset

      # Add spot
      rect = plt.Rectangle([start_x, start_y],
                           width, height, color=color,
                           linewidth=0.001,# if 0 creates gaps between squares
                           zorder=2,
                           alpha=1)
      self.axi.add_patch(rect)
    self.row_end += self.rows + (self._window_offset * 2)

  def save(self, outdir: str, img_id: int):
    """Save plot to file. With img_id."""
    name = self.save_fmt.format(img_id=img_id, fmt='png')
    super(VoteSoft, self).save(outdir, name)
