## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Return probe DataFrame for some rep. Index id. Fields: trueLab, target.
"""

from contextlib import contextmanager
import os
import re
from typing import List, Tuple

import pandas as pd

import attack.config as cnf

# To convert old logs
from attack.store_attack import _LOG_IMAGE_RE  # to parse old logfile
LOG_FILE = 'attack_log.txt'  # to parse old logfile

COLS = [ # How stored and returned, for all probes that were completed
  'id',  # base image id, returned as index
  'trueLab', # original label
  'target' # the attack label attempted
]

DEBUG = False

class ProbeStore(object):
  """Access to probing attempts."""

  def __init__(self, store_base: str):
    self._store_base = store_base # top level directory where we store our data
    self._p_file = None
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

  @contextmanager
  def start(self, attack_store):
    """Prep to store metadata for several probes in attack_stores rep store."""
    with open(os.path.join(attack_store._reps_dir, _META_FILE),
              'w', buffering = 1) as self._p_file:
      self._p_file.write(_META_FILE_HEADER)
      self._p_file.write('   '.join(COLS) + '\n')
      yield

  def add(self, id_true_target: Tuple) -> None:
    """Add data to active probe meta store."""
    self._p_file.write(_LINE_FMT.format(
      id=id_true_target[0], lab=id_true_target[1], tgt=id_true_target[2]))

  def get_meta(self, rep: int) -> pd.DataFrame:
    """Return probe metadata, indexed on base image id. Combined across batches.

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
      # With probe lines from log file
      with open(path) as log_file:
        probe_lines = (probe for probe in map(_LOG_IMAGE_RE.search, log_file)
                       if probe)
        ids, trueLab, target = zip(*[
          (int(probe.group(1)), int(probe.group(2)), int(probe.group(3)))
          for probe in probe_lines])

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

_META_FILE_HEADER = """\
# Metadata about probes to find attacks.
#
# Fields are:
# - id: base image id,
# - trueLab:  original image label
# - target: target label attempted
#
"""

_LINE_FMT = "{id:6d}    {lab:2d}     {tgt:2d}\n"
"""Format for metadata line."""
