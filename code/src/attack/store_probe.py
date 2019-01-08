## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Return probe DataFrame for some rep. Index id. Fields: trueLab, target.
"""

import os
import re
from typing import List

import pandas as pd

import attack.config as cnf

from attack.store_attack import _LOG_IMAGE_RE  # to parse old logfile
LOG_FILE = 'attack_log.txt'  # to parse old logfile

DEBUG = False

class ProbeStore(object):
  """Access to probing attempts."""

  def __init__(self, store_base: str):
    self._store_base = store_base # top level directory where we store our data
    if DEBUG:
      print('\nProbe Store: ', os.path.realpath(store_base))

  def _file_paths(self, rep: int, file_name) -> List:
    """Return paths to filenames in each of reps subdirs."""
    sub_dirs = sorted([entry.name for entry in os.scandir(self._store_base)
                       if entry.is_dir()])
    rep_dirs = (dir_match.group(0)
                for dir_match in map(cnf._REPS_DIR_RE.search, sub_dirs)
                if dir_match and int(dir_match.group(4)) == rep)
    paths = [os.path.join(self._store_base, rep_dir, file_name)
             for rep_dir in rep_dirs]
    return paths

  def get_meta(self, rep: int) -> pd.DataFrame:
    """Return probe metadata, indexed on base image id.

    Index: id
    Columns: trueLab, target
    """
    # DataFrame for each subdir's metafile
    metas = [pd.read_table(path, sep='\s+', comment='#',)
             for path in self._file_paths(rep, _META_FILE)]
    return pd.concat(metas).set_index('id')

  def log_to_meta(self, rep: int) -> None:
    """Create (new style) meta files from (existing) log files."""
    log_paths = self._file_paths(rep, LOG_FILE)
    for path in log_paths:
      # With trial lines from log file
      with open(path) as log_file:
        trial_lines = (trial for trial in map(_LOG_IMAGE_RE.search, log_file)
                       if trial)
        ids, trueLab, target = zip(*[
          (int(trial.group(1)), int(trial.group(2)), int(trial.group(3)))
          for trial in trial_lines])

      # Save DataFrame
      probe = pd.DataFrame({'id': ids, 'trueLab': trueLab, 'target': target})
      head, _ = os.path.split(path)
      with open(os.path.join(head, _META_FILE), 'w') as out_f:
        probe.to_string(out_f, index=False)
      #probe2 = pd.read_table(os.path.join(head, _META_FILE), sep='\s+',)
      #print(probe2)

####
# Internal details

_META_FILE = 'probe_meta.txt'
"""Metadata file, within repetition batch subdirectory of attack base."""
