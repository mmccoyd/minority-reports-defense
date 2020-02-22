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
import pandas as pd
import xarray as xr

from config import cfg
import data
import predict  # for softmax of base images to pick most/least likely target
import predict.config as pred_cnf

from . import _GRID_FILE, _LOG_NAME
from .m_grid_unanimous_vote_soft import VoteGridSoft
from metric.m_unan_vote_soft.m_soft_vote import SoftVoteMetric
from plot_grid import VoteSoft

np.set_printoptions(
  formatter={'int_kind': lambda x: ' ' if x == -1 else str(x)})

THRESHOLDS = [.5, .8, .9, .95, .98, .99, .995, .998]
LABELS = 10

def main(cfg) -> None:
  """Pick and store attack targets."""

  def one_experiment(rep):
    """Pick targets for one repetition."""
    print('\nRepeat', rep)

    # Get data, for true label
    val_labels = builder.as_data(rep=rep)['validation'].trueLab

    # Get prediction grids
    _all_pix, pred_grid, _ids = pred_store.preds(rep, predict.Part.whole)

    # Trim to smaller number of grids
    pred_grid = pred_grid[cfg.lower_start:
                          cfg.lower_start + cfg.lower_num_images]
    val_labels = val_labels[cfg.lower_start:
                            cfg.lower_start + cfg.lower_num_images]

    # Create vote grid
    grid_builder = VoteGridSoft(pred_grid, cfg.vote_size)
    vote_grid, conf_grid, minor_conf = grid_builder.make_grid_batch(pred_grid)

    res_dict = {
      'vote_grid': vote_grid,
      'conf_grid': conf_grid,
      'minor_conf': minor_conf,
      'trueLab': val_labels}
    np.savez_compressed(
      os.path.join(cfg.model_savedir_lnk, _GRID_FILE.format(rep=rep)),
      **res_dict)

    # Score grids
    voter = SoftVoteMetric()
    df = pd.DataFrame(columns=['threshold', 'fp', 'safe'])
    for threshold in THRESHOLDS:
      voter.set_threshold(threshold)
      fp_rate, safe_rate, cert_acc_rate = (
        voter.get_rates(vote_grid, conf_grid, val_labels))
      df = df.append(
        {'threshold': threshold,
         'fp': fp_rate * 100,
         'safe': safe_rate * 100,
         'cert_acc': cert_acc_rate * 100},
        ignore_index=True)

    #print(df, flush=True)
    return df

  with ExitStack() as stack:
    # With our log file
    with open(os.path.join(cfg.model_savedir_lnk, _LOG_NAME), 'w') as f_out:
      with redirect_stdout(f_out):

        # Inputs: pred_store
        pred_store = predict.PredStore(cfg.model_savedir_lnk)# for occl pred
        builder = data.get_builder(cfg, existing=True)

        # Output


        # Check each rep
        results = None
        for rep in cfg.reps:
          df = one_experiment(rep)
          if results is None:
            results = xr.DataArray(df)
            #results.set_coords(['threshold'])
          else:
            results = xr.concat([results, xr.DataArray(df)], 'rep')

        print(f'\n{results}')

        mean = results.mean(axis=0, keep_attrs=True)
        median = results.median(axis=0, keep_attrs=True)
        std = results.std(axis=0, keep_attrs=True)

        print(f"\nMean:\n{mean}")
        print(f"\nmedian:\n{median}")
        print(f"\nSTD:\n{std}")
        print('', flush=True)

        print('Done\n')

if __name__ == '__main__':
  main(cfg)
  print('Done. Lower bound.')
