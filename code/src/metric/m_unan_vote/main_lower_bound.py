## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Find which images are vulnerable to attack.

Input:  Prediction grids

Output: ../results/data_store/model_store/targets
  targets_predict_range[n].gz             w/ target choice per validation image

"""
from contextlib import ExitStack, redirect_stdout
import os
import sys

import numpy as np  # to set seed

from config import cfg
import predict  # for softmax of base images to pick most/least likely target
import predict.config as pred_cnf

from .m_unanimous_vote import UnanimousVoteMetric
from .m_grid_unanimous_vote import VoteGrid
from plot_grid import Vote

np.set_printoptions( # In vote grid, -1 prints as ' '   TODO put in plot_grid
  formatter={'int_kind': lambda x: ' ' if x == -1 else str(x)})

_LOG_NAME = 'certified_log.txt'

def main(cfg) -> None:
  """Pick and store attack targets."""

  def one_experiment(rep):
    """Pick targets for one repetition."""
    print('\nRepeat', rep)

    # Get prediction grids
    pred_grid, _ids = pred_store.get_pred(rep, predict.Part.whole)
    #pred_all_pix, _ids = pred_store.get_pred(rep, predict.Part.whole,
    #                                         all_pixel=True)

    # Trim to smaller number of grids
    pred_grid = pred_grid[cfg.lower_start:
                          cfg.lower_start + cfg.lower_num_images]

    # Create vote grid
    grid_builder = VoteGrid(pred_grid, cfg.vote_size)
    vote_grid = grid_builder.make_grid_batch(pred_grid)

    # Plot some of the grids
    shape = vote_grid.shape
    vote_plot = Vote(shape[1:3], num_labels=shape[3], out_dir=cfg.plots_benign)
    vote_plot.draw_batch(pred_grid[:cfg.lower_plot_num],
                         vote_grid[:cfg.lower_plot_num],
                         range(cfg.lower_max_dissent))

    # Counts of votes per grid, by dissent
    voter = UnanimousVoteMetric()
    counts, no_blank_at = voter.get_counts(vote_grid)
    print(f'\nCounts of votes \n{counts}')
    print(f'\nNo blank at:\n{no_blank_at.transpose()}')

    # Get False positive rate
    fal_pos = voter.get_rates(counts, no_blank_at)

  with ExitStack() as stack:
    # With our log file
    with open(os.path.join(cfg.model_savedir_lnk, _LOG_NAME), 'w') as f_out:
      with redirect_stdout(f_out):

        # Inputs: pred_store
        pred_store = predict.PredStore(cfg.model_savedir_lnk)# for occl pred

        # Output
        #targetstore = predict.PredTargetStore(cfg.target_base)

        # Check each rep
        for rep in range(1):
          one_experiment(rep)

        print('Done\n')

if __name__ == '__main__':
  main(cfg)
  print('Done. Lower bound.')
