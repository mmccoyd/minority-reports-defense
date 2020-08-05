## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Find certified safe and false positive rates for soft voting."""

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
from .m_soft_vote2 import SoftVoteMetric

THRESHOLDS = [.5, .55, .6, .65, .7, .75, .8, .85, .9, .95, .98, .99, .995, .998]
LABELS = 10
FORMATERS = {'threshold': '{:.3f}'.format,
             'label_acc': '{:.1f}'.format,
             'fp': '{:.1f}'.format,
             'benign_acc': '{:.1f}'.format,
             'cert_acc': '{:.1f}'.format,
}
FORMATERS_SD = {'threshold': '{:.3f}'.format,
                'label_acc': '{:.1f}'.format,
                'fp': '{:.2f}'.format,
                'benign_acc': '{:.1f}'.format,
                'cert_acc': '{:.1f}'.format,
}
COLS = ('label_acc', 'fp', 'benign_acc', 'cert_acc')

def main(cfg) -> None:
  """Find certified accurate and false positive rates for soft voting.

  Store intermediate results. Print summary statistices.
  """
  def one_experiment(rep):
    """For one repetition."""
    # Get data, for true label
    val_labels = builder.labels_val_as_iter(rep=rep)
    val_labels = np.fromiter(val_labels, dtype=int)    # HACK

    # Get prediction grids
    _all_pix, pred_grid, _ids = pred_store.preds(rep, predict.Part.whole)

    # Trim to smaller number of grids
    pred_grid = pred_grid[cfg.lower_start:
                          cfg.lower_start + cfg.lower_num_images]
    val_labels = val_labels[cfg.lower_start:
                            cfg.lower_start + cfg.lower_num_images]

    # Create vote grid
    grid_builder = VoteGridSoft(pred_grid, cfg.vote_size)
    vote_grid, conf_grid, majority_vote, max_minor_conf = (
      grid_builder.make_grid_batch(pred_grid))

    # Save intermediate data
    save_dict = {
      'vote_grid': vote_grid,
      'conf_grid': conf_grid,
      'majority_vote': majority_vote,
      'minor_conf': max_minor_conf,
      'trueLab': val_labels}
    np.savez_compressed(
      os.path.join(cfg.model_savedir_lnk, _GRID_FILE.format(rep=rep)),
      **save_dict)

    # Score grids
    voter = SoftVoteMetric()
    result = pd.DataFrame(columns=['threshold', 'fp', 'benign_acc',
                                   'cert_acc'])
    for threshold in THRESHOLDS:
      voter.set_threshold(threshold)
      label_acc_rate, fp_rate, benign_acc_rate, cert_acc_rate = (
        voter.get_rates(vote_grid, conf_grid,
                        majority_vote, max_minor_conf, val_labels))
      row = {'threshold': threshold,
             'label_acc': label_acc_rate * 100,
             'fp': fp_rate * 100,
             'benign_acc': benign_acc_rate * 100,
             'cert_acc': cert_acc_rate * 100}
      result = result.append(row, ignore_index=True)

    return result.set_index(keys='threshold')

  with ExitStack() as stack:
    # With our log file
    with open(os.path.join(cfg.model_savedir_lnk, _LOG_NAME), 'w') as f_out:
      with redirect_stdout(f_out):

        # Inputs: pred_store
        pred_store = predict.PredStore(cfg.model_savedir_lnk)# for occl pred
        builder = data.get_builder(cfg.dataset, cfg.model_input_size,
                                   cfg, existing=True)

        # Get results from each repetition
        accum = xr.Dataset(coords={'rep': pd.Index([])})
        for rep in cfg.reps:
          print(f'\nRepeat {rep}\n')

          # Compute experiment results
          result = one_experiment(rep)
          print(result.to_string(columns=COLS, formatters=FORMATERS),
                flush=True)

          # Accumulate
          accum = xr.concat([accum, xr.Dataset(result, coords={'rep': rep})],
                            'rep',)
          #print(f'Results:\n{accum}')

        # Get Stats
        mean = accum.mean(dim='rep').to_dataframe()
        median = accum.median(dim='rep').to_dataframe()
        std = accum.std(dim='rep').to_dataframe()

        # Print
        for (name, stat) in [('Mean', mean), ('Median', median)]:
          print(f'\n{name}\n'
                f'{stat.to_string(columns=COLS, formatters=FORMATERS)}')
        print(f'\nSTD\n'
              f'{std.to_string(columns=COLS, formatters=FORMATERS_SD)}')
        print('', flush=True)


if __name__ == '__main__':
  main(cfg)
  print('Done. Lower bound.')
