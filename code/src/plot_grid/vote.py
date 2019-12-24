## Copyright (C) 2017-2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Vote grid plot."""

import numpy as np
import matplotlib.pyplot as plt
import sys

from plot_grid.grid import Grid
from plot_grid.grid import _get_lab_freq, _get_lab2grid_color, _color
from plot_grid.grid import FON_SZ, MARG, INDENT, DIGIT_COLORS

class Vote(Grid):
  """Plot vote grid."""
  _window_offset = 1 # how much window center is in. -1 for 3x3 window.
  header = 'Unanimous votes:'

  def __init__(self, pred_grid: np.ndarray, vote_grid: np.ndarray):
    """Save args. Need pred_grid for label_freqs.

    Args: softmax prediction grid and vote grid for one image.
    """
    self.pred_grid = pred_grid
    self.vote_grid = vote_grid
    super(Vote, self).__init__(vote_grid.shape[:2], pred_grid.shape[2])

  def draw(self):
    """Draw the Grid based on its votes."""
    argmax_grid = self.pred_grid.argmax(axis=2)

    # Get labels frequency list
    lab_freqs = _get_lab_freq(argmax_grid)
    lab2grid_color = _get_lab2grid_color(self.num_labels, lab_freqs)

    self._make_unan_vote_grid(self.vote_grid, lab2grid_color)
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
                            ) -> None: #use: grid_picture
    """Plot array of confidences."""
    for (row, col) in np.ndindex((self.rows, self.cols)):
      lab = vote_grid[row, col, 0]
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
