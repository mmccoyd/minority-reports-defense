## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Test harness to create preds_target store.
"""
import types
import os.path

import attack.preds_target as pt

ATTACK_BASE_QUANTIFY = '../../results/attack_q'  # symlink to needed dir

def main(args):
  """Call API to load data file, print some values as check."""

  ts = pt.PredTargetStore(ATTACK_BASE_QUANTIFY)
  targets = ts.getrep(0)
  print('array shape', targets.shape)
  print('array dtype', targets.dtype)
  print('array [0]', targets[0])
  print('ids 10', targets.id[0:10])

  print(pt._SAVE_FMT)

  # save test
  cols = targets[['id', 'origLab']]
  cols = targets['id']
  print('cols shape', cols.shape)
  print('cols dtype', cols.dtype)
  ts._save(targets, 'foo0.gz')


def parse_args() -> None:
  """Fake parse arguments. Interface from command line to argument passing."""
  args = types.SimpleNamespace(attack_base = ATTACK_BASE_QUANTIFY)
  main(args)

if __name__ == '__main__':
  parse_args()
