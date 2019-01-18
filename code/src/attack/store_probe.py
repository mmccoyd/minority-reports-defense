## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Return probe DataFrame for some rep. Create rep batch metadata.

Index id. Fields: trueLab, target.
"""

from contextlib import contextmanager, redirect_stdout
import datetime
import os
import re
from typing import List, Tuple

import pandas as pd

from config import TIME_FORMAT

import attack.config as att_cnf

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
    self._rb_dir = None # dir for repetition batch

    if DEBUG:
      print('\nProbe Store: ', os.path.realpath(store_base))

  def _file_paths(self, rep: int, file_name) -> List:
    """Return paths to filenames in each of reps subdirs."""
    sub_dirs = sorted([entry.name for entry in os.scandir(self._store_base)
                       if entry.is_dir()])
    rep_dirs = (dir_match.group(0)
                for dir_match in map(att_cnf._REPS_DIR_RE.search, sub_dirs)
                if dir_match and int(dir_match.group(4)) == rep)
    paths = [os.path.join(self._store_base, rep_dir, file_name)
             for rep_dir in rep_dirs]
    return paths

  @contextmanager
  def create_rep_batch(self, size: int, conf: int, rep: int, start_img: int):
    """Make next repetition batch store. Redirect stdout there. Metafile."""
    now = datetime.datetime.now().strftime(TIME_FORMAT)

    # Create rep batch dirs
    self._rb_dir = os.path.join(
      self._store_base, att_cnf._REPS_DIR.format(rep=rep, size=size,
                                                 conf=conf, start_img=start_img,
                                                 now=now))
    os.makedirs(os.path.join(self._rb_dir, att_cnf._ORIG_DIR))
    os.makedirs(os.path.join(self._rb_dir, att_cnf._ATTACK_DIR))

    # Redirect stdout to log, start metafile, yield
    with open(os.path.join(self._rb_dir, _PROBE_LOG), 'w', buffering = 1) as f:
      with redirect_stdout(f):
        # Metafile
        with open(os.path.join(self._rb_dir, _META_FILE), 'w',
                  buffering = 1) as self._p_file:
          self._p_file.write(_META_FILE_HEADER)
          self._p_file.write('   '.join(COLS) + '\n')
          yield

  def add(self, id_true_target: Tuple) -> None:
    """Add data to active probe meta store."""
    self._p_file.write(_M_LINE_FMT.format(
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
    log_paths = self._file_paths(rep, _PROBE_LOG)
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

_PROBE_LOG = 'probe_log.txt'
"""File where log attempts and grid of success positions."""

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

_M_LINE_FMT = "{id:6d}    {lab:2d}     {tgt:2d}\n"
"""Format for metadata line."""

_LOG_IMAGE_FMT = (
  'New image: id {id}, label {lab}, confidence {conf_o:6.4f} -> '
  'target {tgt} confidence {conf_t}')
"""Line used in log file, not really part of probe store.""" # TODO move

_LOG_IMAGE_RE = re.compile('New image: id (\d+).+label (\d+).+ target (\d+)')
"""Point in attack log of trying each image. To parse old log -> meta."""
