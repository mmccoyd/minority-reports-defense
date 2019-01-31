## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Pick and store data randomization for use by each experiment repetition.

Create data_<dataset>_<now>_trim<t>_r<n>/, with data<foo> files for data store.

Config read from data.cfg, common and data sections:
  results_base, reps, dataset, ...

# Usage
````
  src$ python3 -m main_data_prep
````
"""
from contextlib import ExitStack, redirect_stdout, suppress
import datetime
import os
import random

import yaml
import numpy as np

from config import cfg
import data

def run(cfg) -> None:
  """Pick and save random image ids for several repetitions of an experiment."""

  with ExitStack() as stack:

    # Make new save base dir, based on current data time
    now = datetime.datetime.now().strftime(cfg.time_format)
    print(now, flush=True)
    savedir = os.path.join(cfg.results_base,
                           cfg.data_results_subdir_fmt).format(cfg, now=now)
    os.makedirs(savedir)

    # Add symlink to data_store
    if cfg.data_symlink_create:
      link = os.path.join(cfg.results_base, cfg.store_base)
      with suppress(FileNotFoundError):
        os.remove(link)
      os.symlink(os.path.relpath(savedir, cfg.results_base), link)

    # Start log file
    log = stack.enter_context(open(os.path.join(savedir,
                                                'data_prep_log.txt'), 'w'))
    stack.enter_context(redirect_stdout(log)) # fix: never exit context

    # Get dataset and model store, as image source and place to store models
    dataset = data.get_store(savedir, cfg.dataset, trim=cfg.data_trim)


    # Create image source for each repeat
    for rep in range(cfg.reps):
      print('\nRepetition {}\n'.format(rep), flush=True)

      # Seed random number generator for this repetition
      random.seed(cfg.data_seeds[rep])
      np.random.seed(cfg.data_seeds[rep])

      # Create image source as new randomized data generator
      _ = dataset.new_gen_factory(rep)

    print('Done.')


if __name__ == '__main__':
  # Run with loaded cfg
  run(cfg)
  print('Done data prep.')  # should go to console, regardless of logging.
