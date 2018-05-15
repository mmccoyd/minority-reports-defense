## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Test harness to create preds_target store.
"""

import types

import attack

ATTACK_BASE_QUANTIFY = '../../results/attack_t'  # symlink to needed dir

def main(args):
  """Call API to load data file, print some values as check."""

  # Get target store
  target_store = attack.get_target_store(ATTACK_BASE_QUANTIFY)

  # Get targets, print some
  for rep in range(3):
    rep_data = target_store.get_rep(rep)
    print('Rep {}'.format(rep))
    print('array shape', rep_data.shape)
    print('array dtype', rep_data.dtype)
    print('array [0]', rep_data[0])
    print('ids 6', rep_data.id[0:6])

    # save test
    if False:
      cols = rep_data[['id', 'origLab']]
      cols = rep_data['id']
      print('cols shape', cols.shape)
      print('cols dtype', cols.dtype)
      target_store._save(rep_data, 'foo0.gz')


def parse_args() -> None:
  """Fake parse arguments. Interface from command line to argument passing."""
  args = types.SimpleNamespace(attack_base = ATTACK_BASE_QUANTIFY)
  main(args)

if __name__ == '__main__':
  parse_args()
