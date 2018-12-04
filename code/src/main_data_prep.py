## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Pick and store data randomization for models.

Create <dataset>_<date>_trim<t>_r<n>/, with data<foo> entries for data store.

Optionally <trim> down the data set before starting.
By default, symlink 'store_base' to data store.

# Examples
````
  Real:
  src$ python3 -m main_data_prep -repeats 3
````
"""

import argparse
from contextlib import ExitStack, redirect_stdout, suppress
import datetime
import os
import random

import numpy as np

from config import TIME_FORMAT, RESULTS_BASE

import data
import model  # for default trim

DEFAULT_STORE_BASE = os.path.join(
  RESULTS_BASE, "gtsrb_{0.now}_trim{0.trim}_r{0.repeats}")

SEEDS = [0, 1, 2]

def run(args) -> None:
  """Train and save models for all ignore area locations."""

  with ExitStack() as stack:

    # Save and print time
    args.now = datetime.datetime.now().strftime(TIME_FORMAT)
    print(args.now)

    # CD to new save base dir
    savedir = args.store_base.format(args)
    os.makedirs(savedir)
    os.chdir(savedir)

    # Add symlink to data_store
    if not args.no_symlink:
      link = os.path.join(RESULTS_BASE, model.DEFAULT_STORE_BASE)
      with suppress(FileNotFoundError):
        os.remove(link)
      os.symlink(os.getcwd(), link)

    # Start log file
    log = stack.enter_context(open('data_prep_log.txt', 'w'))
    stack.enter_context(redirect_stdout(log)) # fix: never exit context

    # Get dataset and model store, as image source and place to store models
    dataset = data.get_store('.', args.dataset, trim=args.trim)

    # Create image source for each repeat
    for rep in range(args.repeats):
      print('\nRepetition {}\n'.format(rep), flush=True)

      # Seed random number generator for this repetition
      random.seed(SEEDS[rep])
      np.random.seed(SEEDS[rep])

      # Create image source as new randomized data generator
      _ = dataset.new_gen_factory(rep)

    print('Done.')


def parse_args() -> None:
  """Parse arguments."""
  parser = argparse.ArgumentParser(
    add_help=True, description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter)

  parser.add_argument(
    '-trim', type=int, default=model.DEFAULT_TRIM_GTSRB,
    help="When to stop reading data for train/val sets. "
    "700 fast, 6000 decent,  None full dataset. (default: %(default)s)",
  )
  parser.add_argument(
    '-repeats', type=int, default=model.DEFAULT_REPEATS,
    help="Number of repetitions of experiments to find median. "
    "3 at minimum for good science, 5 is good, 10 is sufficient"
    " (default: %(default)s)",
  )
  parser.add_argument(
    '-store_base', default=DEFAULT_STORE_BASE,
    help="Where to save experiment (models and datasets). "
         "(default: %(default)s)",
  )
  parser.add_argument(
    '-no-symlink', action='store_true',
    help="Do not create a symlink from <savebase>/models to the produced"
    " models dir. (default: %(default)s)",
  )

  args = parser.parse_args()
  args.dataset = 'GTSRB'

  run(args)
  print('Done trainmodels.')  # should go to console, regardless of logging.

if __name__ == '__main__':
  parse_args()
