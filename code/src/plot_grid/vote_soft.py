## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Plot the vote soft grid."""

from io import StringIO
import sys
from typing import Tuple, List

import numpy as np
import matplotlib.pyplot as plt

from config import cfg
from .base import Base, tostr
from .base import _get_lab_freq, _get_lab2grid_color, _color
from .base import FON_SZ, MARG, INDENT, DIGIT_COLORS

class VoteSoft(Base):
  """Plot vote grid."""
  _window_offset = 1 # how much window center is in. 1 for 3x3 window.

  header = r'Soft vote grid (grayed below $\tau = {0.vote_threshold}$)'
  save_fmt = 'img{0.img_id}_vote_soft.{0.file_fmt}'

  def _footer(self, minority_conf: float):
    """Show header for footer."""
    self.row_end += 1.0  # used as baseline
    self.axi.text(-0.5, self.row_end,
                  f'Highest minority confidence: {minority_conf:4.2f}',
                  color='white', fontsize=FON_SZ)
    self.row_end += 0.4  # used as baseline
    self.row_end += 1  # for later and to align with pred grid

  def draw_batch(self, img_ids: List,
                 pred_grid: np.ndarray, vote_grid: np.ndarray,
                 conf_grid: np.ndarray, minor_conf: np.ndarray):
    """Draw each in batch, for range of dissents.

    Args: conf_grid is sum of conf within window. Likely 0..9."""
    for img_id, pred, vote, conf, minor in zip(
        img_ids, pred_grid, vote_grid, conf_grid, minor_conf):
      if False:
        print(tostr(vote, conf), file=sys.stderr)
      self.save(pred, vote, conf, minor, img_id)

  def save(self, pred_grid: np.ndarray, vote_grid: np.ndarray,
           conf_sum_grid: np.ndarray, minor_conf: float, img_id: int):
    """Draw vote soft grid, in colors for pred_grid."""
    self.img_id=img_id
    self.vote_threshold = cfg.lower_plot_threshold

    # Get labels frequency list
    argmax_grid = pred_grid.argmax(axis=2)
    lab_freqs = _get_lab_freq(argmax_grid)
    lab2grid_color = _get_lab2grid_color(self.num_labels, lab_freqs)

    # Plot
    self._make_soft_vote_grid(vote_grid, conf_sum_grid, lab2grid_color)
    self._header()
    self._footer(minor_conf)

    # Set plot size
    self.axi.set_xlim(
      left=-0.5 -MARG,
      right=self.cols - 1 + 0.5 + (self._window_offset * 2) + MARG)
    self.axi.set_ylim(
      top=self.row_start - MARG,
      bottom=self.row_end + MARG)

    plt.draw()
    self.save_to_file()
    self.reset_figure()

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
      alpha = 1 if con > cfg.lower_plot_threshold else cfg.lower_plot_low_alpha
      rect = plt.Rectangle([start_x, start_y],
                           width, height, color=color,
                           linewidth=0.001,# if 0 creates gaps between squares
                           zorder=2,
                           alpha=alpha)
      self.axi.add_patch(rect)
    self.row_end += self.rows + (self._window_offset * 2)
