## Copyright (C) 2017-2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Vote grid plot."""

import sys
from typing import Tuple, List

import numpy as np
import matplotlib.pyplot as plt

from .base import Base
from .base import _get_lab_freq, _get_lab2grid_color, _color
from .base import FON_SZ, MARG, INDENT, DIGIT_COLORS

class Vote(Base):
  """Plot vote grid."""
  _window_offset = 1 # how much window center is in. -1 for 3x3 window.

  header = 'Unanimous vote:'
  save_fmt = 'img{0.img_id}_vote{0.dissent}.{0.file_fmt}'

  def _footer(self):
    """Show header for footer."""
    self.row_end += 1.0  # used as baseline
    self.axi.text(-0.5, self.row_end, 'Vote labels:',
                  color='white', fontsize=FON_SZ)
    self.row_end += 0.4  # used as baseline

  def _show_key(self, votes) -> None: # use: grid_picture
    """Show key of label colors and frequencies."""
    base_spacing = 2.0 # label -> label
    for place, (lab) in enumerate(votes):
      color, dig_color = _color(place), DIGIT_COLORS[place]
      loc = [INDENT + place * base_spacing - 0.5, self.row_end]
      self.axi.text(loc[0], loc[1], '{}'.format(lab),
                    color=dig_color, va='top', fontsize=FON_SZ,
                    bbox=dict(facecolor=color, edgecolor=color, pad=0))
    self.row_end += 1

  def draw_batch(self, img_ids: List,
                 pred_grid: np.ndarray, vote_grid: np.ndarray,
                 dissent_range):
    """Draw each in batch, for range of dissents."""
    for img_id, pred, vote in zip(img_ids, pred_grid, vote_grid):
      for dissent in dissent_range:
        self.save(pred, vote, dissent=dissent, img_id=img_id)

  def save(self, pred_grid: np.ndarray, vote_grid: np.ndarray, dissent: int,
           img_id: int):
    """Draw vote grid, for dissent, in colors for pred_grid."""
    self.img_id = img_id
    self.dissent = dissent

    # Get labels frequency list
    argmax_grid = pred_grid.argmax(axis=2)
    lab_freqs = _get_lab_freq(argmax_grid)
    lab2grid_color = _get_lab2grid_color(self.num_labels, lab_freqs)

    # Plot
    HACK_VOTES = [7]
    self._make_unan_vote_grid(vote_grid, lab2grid_color)
    self._header()
    self._footer()
    self._show_key(HACK_VOTES)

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

  def _make_unan_vote_grid(self,
                           vote_grid: np.ndarray,
                           lab2grid_color: np.ndarray,#lookup array lab->place
                            ) -> None: #use: grid_picture
    """Plot array of confidences."""
    for (row, col) in np.ndindex((self.rows, self.cols)):
      lab = vote_grid[row, col, self.dissent]
      #print('lab {}, con {}, place {}'.format(lab, con, lab_place))
      if lab != -1:
        lab_place = lab2grid_color[lab]
        color = _color(lab_place)
        size = 1
        rect = plt.Rectangle([col + self._window_offset - 0.5,
                              row + self._window_offset - 0.5],
                             size, size, color=color,
                             linewidth=0.001,# if 0 creates gaps between squares
                             zorder=2,
                             alpha=1)
        self.axi.add_patch(rect)
    self.row_end += self.rows + (self._window_offset * 2)
