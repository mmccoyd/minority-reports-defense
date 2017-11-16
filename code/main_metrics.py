## main_vote_grid.py - Find vote area cross entropies from classification file
##
## Copyright (C) 2017, Won Park <wonpark@berkeley.edu>,
##                     Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Find vote area cross entropies from classification file

Usage:
  Validation images, in ../results/models/models:
  $ python3 -m main_vote_grid

  Attack images, in ../results/attacks/
  $ python3 -m main_vote_grid -use-attack

"""

import argparse
import contextlib
from  math import ceil, floor, log
import os
from typing import Tuple

import numpy as np
import numpy.ma as ma

from config import DEFAULT_GRIDSBASE
from config import DEFAULT_GRIDS_VALIDATION, DEFAULT_GRIDS_ATTACK

def parse_input_file(args):
  """
  Parse input file, save cross entropy to new file.
  """
  # pylint: disable=too-many-locals
  # Set file for validation or attack predicts
  file = DEFAULT_GRIDS_ATTACK if args.use_attack else DEFAULT_GRIDS_VALIDATION
  args.predicts = os.path.join(DEFAULT_GRIDSBASE, file)
  link = os.path.join(DEFAULT_GRIDSBASE,
                      os.path.splitext(file)[0] + '_cross.npz')

  # Get real predicts file name
  args.predicts = os.path.realpath(args.predicts)

  # Read .npz file
  input_data = np.load(args.predicts)
  config = input_data['config'][0].view(np.recarray)

  # Find cross of prediction for each repeat
  res_dict = {}
  for rep in [0] if args.use_attack else range(config.repeats):

    full_net_preds = input_data['full_net{}'.format(rep)].astype(np.float32)

    res_dict['cross_full{}'.format(rep)] = cross_full

  # Save cross entropy. Symlink it.
  head, tail = os.path.split(args.predicts)
  base, _ = os.path.splitext(tail)
  npz_file = os.path.join(head, base + STAT_NAME + '_cross.npz')
  np.savez_compressed(npz_file, **res_dict)
  with contextlib.suppress(FileNotFoundError):
    os.remove(link)
  os.symlink(npz_file, link)


def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(add_help=True, description=__doc__)

  parser.add_argument(
    '-use-attack', action='store_true',
    help="Use attack prediction file, not validation prediction file.",
  )

  args = parser.parse_args()
  parse_input_file(args)

if __name__ == '__main__':
  parse_args()
