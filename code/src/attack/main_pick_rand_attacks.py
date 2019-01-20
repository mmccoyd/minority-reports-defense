## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Pick a random attack for each successful base. Store sub dir and name in file.

Read meta data files from main_quantify.
 in each subdir for each separate batch/range and rep of attack bases.

Doesn't use the attack store api as we need the directory names as well. HACKISH

TODO get reps from attack base.
"""

import os
from random import randrange
import re

import pandas as pd

from config import RESULTS_BASE
import attack.config as att_cnf
import attack.store_attack as att_store

REPS = 3
ATTACK_BASE = os.path.join(RESULTS_BASE, 'attack_t')  # attack run dirs parent
META_FILE = 'attack_meta'  # Gives success positions
PICKED_FILE = os.path.join(ATTACK_BASE, 'picked_attacks{rep}.txt')

def pick_paths(attack_base: str, rep: int, out_file):
  """Pick paths, save."""
  # Subdir matches, for this repetition
  sub_dirs = sorted([entry.name for entry in os.scandir(attack_base)
                     if entry.is_dir()])
  rep_dirs = (dir_match.group(0)
              for dir_match in map(att_cnf._REPS_DIR_RE.search, sub_dirs)
              if dir_match and int(dir_match.group(4)) == rep)

  # Collect and pick paths, from attacks in sub dirs
  for rep_batch_dir in rep_dirs:

    # Attack meta data, for this batch
    att_meta = pd.read_table(
      os.path.join(attack_base, rep_batch_dir, att_store._META_FILE),
      sep='\s+', comment='#',)

    # Collect by base id
    grouped = att_meta.groupby('id')
    for name, group in grouped:
      num = group.shape[0]
      pick = randrange(num)

      # Store each to disk
      for the_one_row in group.iloc[pick:pick+1].itertuples():
        out_file.write('{} {}\n'.format(
          rep_batch_dir,
          att_store._ATTACK_FMT2.format(the_one_row)))

def main(_args):
  """Run for all reps."""
  for rep in range(REPS):
    with open(PICKED_FILE.format(rep=rep), 'w') as out_file:
      pick_paths(ATTACK_BASE, rep, out_file)

if __name__ == '__main__':
  main(0)
