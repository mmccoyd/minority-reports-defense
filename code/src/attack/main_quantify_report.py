## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Tabulate quantification success of attacks, for some base cutoff, by rep.

Input:
  logs and success image lists of attack.main_quantify
"""

import os
import os.path
import re

import numpy as np

from config import RESULTS_BASE
from attack.store_attack import ATTACK_COLS, _REPS_DIR_RE, _LOG_IMAGE_RE

REPS = 3
MAX_BASES = 100
ATTACK_BASE = os.path.join(RESULTS_BASE, 'attack_t')  # attack run dirs parent

LOG_FILE = 'attack_log.txt'   # Gives image ids tried
META_FILE = 'attack_meta'     # Gives success positions

def get_rep_to_max(sub_dir_matches, rep, max_bases):
  """Tabulate repetiton to max bases base images."""

  # This repetition's batch subdirs
  batches = [match for match in sub_dir_matches if int(match.group(4)) == rep]

  # Init counts
  done = False
  num_bases = 0  # those that are correctly labeled i.e used in log
  num_success = 0  # those with at least one attack position
  num_attack_img = 0  # total of such attack positions

  for batch in batches:
    size, conf, dir_rep, start, name = (
      int(batch.group(1)), float(batch.group(2)),
      int(batch.group(4)), int(batch.group(5)),
      batch.group(0))

    b_bases, b_succ, b_imgs = 0, 0, 0  # batch bases, successes, attack imgs

    # Meta data for success position count
    meta = np.loadtxt(os.path.join(ATTACK_BASE, name, META_FILE),
                      dtype=ATTACK_COLS, ndmin=2, skiprows=2)
    meta = meta.view(np.recarray)
    attack_bases = np.unique(meta.id)

    # With trial lines from log file
    with open(os.path.join(ATTACK_BASE, name, LOG_FILE)) as log_file:
      trial_lines = (trial for trial in map(_LOG_IMAGE_RE.search, log_file)
                     if trial)

      # For trail lines, increment bases
      for trial in trial_lines:
        b_bases += 1

        # If succeeded, increment atacks
        id = int(trial.group(1))
        if id in attack_bases:
          b_succ += 1
          b_imgs += meta[meta.id == id].size

        if b_bases == max_bases - num_bases:
          done = True
          break # from lines of batch

    # Add batch counts to total
    num_bases += b_bases
    num_success += b_succ
    num_attack_img += b_imgs

    # Debug print stats of this batch
    print(
      'size: {:2d}, conf: {:4.2f}, rep: {:1d} start: {:3d}  bases: {:2d} ->'
      ' attacks: {:2d}, pos: {:5d}'
      ' rate: {:4.2f}, avg of succ: {:4.0f}, '
      ''.format(
        size, conf, rep, start, b_bases,
        b_succ, b_imgs,
        b_succ / b_bases, b_imgs / b_succ,
      ), flush=True)

    if done:
      break

  return (num_bases,
          num_success / num_bases,
          num_attack_img / num_success)


def main(args):
  """For subdirs, scan log for completed base images, scan file for success.

  Sub dirs are rep, occlude size, min confidence, base image range.
  """
  sub_dirs = sorted([entry.name for entry in os.scandir(ATTACK_BASE)
                     if entry.is_dir()])
  matches = [match for match in map(_REPS_DIR_RE.search, sub_dirs)]

  for rep in range(REPS):
    num_bases, succ_rate, avg_succ_pos = get_rep_to_max(
      matches, rep, MAX_BASES)
    print(
      'Rep {} first {} bases:\n '
      '  attack success rate: {:5.1f}%, avg pos/success: {:4.0f}\n'.format(
        rep, num_bases, succ_rate * 100.0, avg_succ_pos),
      flush=True)


if __name__ == '__main__':
  main(0)
