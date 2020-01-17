## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Plot some grids from existing data file, for rep=0."""

import os
import sys

import numpy as np  # to set seed

from config import cfg
import predict  # for softmax of base images to get colors
from . import _GRID_FILE
from plot_grid import Vote

PLOT_IDS = [0, 8, 9, 18, 20, 36, 41, 43, 49]   # TODO get in a config.

def main(cfg) -> None:
  """Plot selected vote grids to file."""
  rep = 0

  # Get prediction grids
  pred_store = predict.PredStore(cfg.model_savedir_lnk)# for occl pred
  pred_grid, _ids = pred_store.get_pred(rep, predict.Part.whole)

  # Read data file
  data = np.load(os.path.join(cfg.model_savedir_lnk,
                              _GRID_FILE.format(rep=rep) + '.npz'))
  vote_grid = data['vote_grid']

  # Plot some grids
  rows_cols = vote_grid.shape[1:3]
  num_labels = vote_grid.shape[3]
  vote_plot = Vote(rows_cols, num_labels=num_labels, out_dir=cfg.plots_benign)
  vote_plot.draw_batch(PLOT_IDS, pred_grid[PLOT_IDS], vote_grid[PLOT_IDS],
                       range(cfg.lower_max_dissent))

if __name__ == '__main__':
  main(cfg)
