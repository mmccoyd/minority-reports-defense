## Copyright (C) 2017, 2018, 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Accuracy stats across the grid."""

import os
from typing import Tuple, Iterator

import numpy as np
import pandas as pd

from config import cfg
import app
import data # id, trueLab, image (from Data store)
import predict  # all_pixel and grid predictions
from plot_grid import tostr, Pred

from plot.util import cross_ent2str


STORE_BASE = os.path.join(cfg.results_base, 'store_base')
STORE_BASE_ATTACK = os.path.join(cfg.results_base, 'store_base')

DEBUG = True

def preds(self, rep: int, part_enum: int,
          return_all_pix: bool = True,
          return_grid: bool = True,
          return_id: bool = False
          ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Return tuple (all_pix_preds, grid_preds, names/ids)."""
  all_pix, grid, ids = self.preds(rep, part_enum)
  ret = ()
  if return_all_pix:
    ret += (all_pix,)
  if return_grid:
    ret += (grid,)
  if return_id:
    ret += (ids)
  return ret

def stats(trueLab: Iterator[int], grid_softmax): # Iterator over float 2D grid
  """Mean accuracy for each grid position. grid shape 'Iter([_, _, labels]`."""
  count = None # grid of counts of those correctly labeled
  for i, (lab, grid) in enumerate(zip(trueLab, grid_softmax)): # [_, _, labels]
    if count is None:
      count = np.zeros_like(grid[:, :, 0], dtype=np.uint)
    # Increment whose correct
    argmax = np.argmax(grid, axis=-1) # shape [_, _]
    correct = np.equal(argmax, lab)
    count += correct
    #if i < 10: # Debug
    #  print(f'{lab}\n{grid}\n{correct}')
  return count / i

def open_log(path):
  """Redirect stdout to file."""
  with open(path, 'w') as f:
    with redirect_stdout(f):
      yield

def main(cfg):
  """Find accuracy across grid."""

  with open(os.path.join(cfg.model_savedir_lnk, 'pred_stats.txt'), 'w') as log:

    # Get reps from model store
    reps = app.ModelStore(store_base = cfg.model_savedir_lnk).repeats

    # Get prediction store and data builter
    pred_store = predict.PredStore(cfg.model_savedir_lnk)# for occl pred
    builder = data.get_builder(cfg.dataset, cfg.model_input_size, cfg,
                               existing=True)

    # Errors for each repetition
    dec_accum = pd.DataFrame(columns=range(11))
    for rep in range(reps):
      log.write(f'\nRepeat {rep}\n')

      # Get grid prediction and truelabel
      all_pix_softmax, grid_softmax = preds(pred_store, rep, predict.Part.whole)
      num_preds, rows, cols, _ = grid_softmax.shape
      trueLab = builder.labels_val_as_iter(rep)

      with np.printoptions(linewidth=150, formatter={'int': '{:4}'.format}):
        # Print errors by location
        mean = stats(trueLab, iter(grid_softmax))   # numpy.nditera
        debug = ((1 - mean) * 1000).astype(int)
        log.write(f'Errors per 1000:\n{debug}\n')

        # Print errors by decile
        decile = np.linspace(0, 1, 11)
        errors = np.quantile(debug, decile).astype(int)
        log.write('Decile errors per 1000:\n')
        log.write(f"{pd.DataFrame({'errors': errors}).T}\n\n")
        dec_accum = dec_accum.append(pd.Series(errors), ignore_index=True)

    # Summary decile stats
    df = pd.DataFrame({'errors': np.median(dec_accum, axis=0)})
    std = pd.DataFrame({'std': np.std(dec_accum, axis=0)})
    with pd.option_context('display.float_format', '{:.1f}'.format):
      log.write('\n'
                'Decile median errors per 1000:\n'
                f"{df.T}\n\n"
                f'{std.T}\n')

if __name__ == '__main__':
  main(cfg)
  print('Done. Predict grid stats.')
