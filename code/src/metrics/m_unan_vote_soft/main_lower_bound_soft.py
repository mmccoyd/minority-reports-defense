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

from metrics.m_unan_vote_soft.m_grid_unanimous_vote_soft import VoteGridSoft
#from metrics.m_unan_vote_soft.m_unanimous_vote_2 import UnanimousVoteMetric
from plot_grid.vote_soft import VoteSoft

np.set_printoptions(
  formatter={'int_kind': lambda x: ' ' if x == -1 else str(x)})

# Which images
LABELS = 10
START_IMAGE = 0


_LOG_NAME = 'certified_log.txt'

def main(cfg) -> None:
  """Pick and store attack targets."""

  def one_experiment(rep):
    """Pick targets for one repetition."""
    print('\nRepeat', rep)

    # Get prediction grids
    pred_grid, _ids = pred_store.get_pred(rep, predict.Part.whole)
    pred_all_pix, _ids = pred_store.get_pred(rep, predict.Part.whole,
                                             all_pixel=True)

    # Trim to smaller number of grids
    pred_grid = pred_grid[START_IMAGE:START_IMAGE + cfg.lower_num_images]
    pred_all_pix = pred_all_pix[START_IMAGE:START_IMAGE + cfg.lower_num_images]

    # Create vote grid
    grid_builder = VoteGridSoft(pred_grid, cfg.vote_size)
    vote_grid, conf_grid = grid_builder.make_grid_batch(pred_grid)

    # Plot object
    soft_plot = VoteSoft((vote_grid[0].shape[:2] + (LABELS,)))

    #    for vote, conf in zip(vote_grid, conf_grid):
    print(soft_plot.tostr(vote_grid[0], conf_grid[0]), file=sys.stderr)
    print(soft_plot.tostr(vote_grid[1], conf_grid[1]), file=sys.stderr)
    print(soft_plot.tostr(vote_grid[2], conf_grid[2]), file=sys.stderr)

    # Show/save one vote grid
    img_num = 2
    dissent = 0
    vote_plot.draw(pred_grid[img_num], vote_grid[img_num], dissent)
    print(vote_plot, file=sys.stderr)
    vote_plot.save(cfg.plots_benign, img_num, dissent)
    #vote_plot.show()

    # Tally votes per grid
    voter = UnanimousVoteMetric()
    tally, no_blank_at = voter.get_tally(vote_grid)
    print(f'\nTally \n{tally}')
    print(f'\nNo blank at:\n{no_blank_at.transpose()}')

    # Get False positive rate
    fal_pos = voter.get_rates(tally, no_blank_at)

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
