## Copyright (C) 2017-2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Vote grid plot."""

import sys
from typing import Tuple

import numpy as np
import matplotlib.pyplot as plt

from .base import Base
from .base import _get_lab_freq, _get_lab2grid_color, _color
from .base import FON_SZ, MARG, INDENT, DIGIT_COLORS

class Vote(Base):
  """Plot vote grid."""
  _window_offset = 1 # how much window center is in. -1 for 3x3 window.

  header = 'Unanimous votes:'
  save_fmt = 'img{img_id}_vote{dissent}.{fmt}'

  def __init__(self, rows_cols_labels: Tuple):
    """Pass args to parent."""
    rows, cols, labels = rows_cols_labels
    super(Vote, self).__init__((rows, cols), labels)

  def draw_batch(self, pred_grid: np.ndarray, vote_grid: np.ndarray,
                 dissent_range, plots_dir):
    """Draw each in batch, for range of dissents."""
    num_imgs = pred_grid.shape[0]
    for img_num in range(num_imgs):
      for dissent in dissent_range:
        self.draw(pred_grid[img_num], vote_grid[img_num], dissent=dissent)
        self.save(plots_dir, img_num, dissent)
        self.reset_figure()

  def draw(self, pred_grid: np.ndarray, vote_grid: np.ndarray, dissent: int):
    """Draw vote grid, for dissent, in colors for pred_grid."""

    # Get labels frequency list
    argmax_grid = pred_grid.argmax(axis=2)
    lab_freqs = _get_lab_freq(argmax_grid)
    lab2grid_color = _get_lab2grid_color(self.num_labels, lab_freqs)

    # Plot
    self._make_unan_vote_grid(vote_grid, lab2grid_color, dissent)
    self._header()

    # Set plot size
    self.axi.set_xlim(
      left=-0.5 -MARG,
      right=self.cols - 1 + 0.5 + (self._window_offset * 2) + MARG)
    self.axi.set_ylim(
      top=self.row_start - MARG,
      bottom=self.row_end + MARG)

    plt.draw()

  def _make_unan_vote_grid(self,
                           vote_grid: np.ndarray,
                           lab2grid_color: np.ndarray,#lookup array lab->place
                           dissent: int,
                            ) -> None: #use: grid_picture
    """Plot array of confidences."""
    for (row, col) in np.ndindex((self.rows, self.cols)):
      lab = vote_grid[row, col, dissent]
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

  def save(self, outdir: str, img_id: int, dissent: int):
    """Save plot to file. With img_id, dissent."""
    name = self.save_fmt.format(img_id=img_id, dissent=dissent, fmt='png')
    super(Vote, self).save(outdir, name)
