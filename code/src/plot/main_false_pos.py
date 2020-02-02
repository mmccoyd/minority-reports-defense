## Copyright (C) 2018, Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENSE file in the root code directory.

"""
Does nothing actually. Start of false postives, but hacked that into examples.

Show false positive rate by class.
"""

import argparse
import os
import pandas as pd
import numpy as np

from config import RESULTS_BASE

import metrics
import prediction

DEFAULT_STORE_BASE = os.path.join(RESULTS_BASE, 'store_base')

REP = 0

def main(args):
  """Show false positives."""

  # Names w/ class from predictions
  pred_store = prediction.get_store(args.store_base)
  _grid_preds, names = pred_store.get_pred(REP, prediction.Part.whole,
                                           all_pixel=False)
  print('names shape', names.shape)

  # Class id array
  name_tups = np.zeros((names.shape[0], 3), dtype = np.int32)
  for i, (cls, track, frame) in enumerate(names):
    name_tups[i] = cls, track, frame
  #print(name_tups[:10])

  trials = pd.DataFrame({'trueLab' : trueLabs}, index=ids)

  # Metrics
  met_benign_store = metrics.get_store(args.store_base)
  met_benign, met_names = met_benign_store.read_metrics(REP)

  # Unan vote metric
  met_unan = met_benign[:, 3]
  print('met unan shape', met_unan.shape)
  #print(met_unan[:20])


def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(add_help=True, description=__doc__)

  parser.add_argument(
    '-store_base', default=DEFAULT_STORE_BASE,
    help="Where to save experiment (models and datasets). "
         "(default: %(default)s)",
  )

  args = parser.parse_args()
  main(args)
  print('Done false pos.') # should go to console, regardless of logging.

if __name__ == '__main__':
  parse_args()
