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
  save_fmt = 'img_{img_id}_vote{dissent}.{fmt}'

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
