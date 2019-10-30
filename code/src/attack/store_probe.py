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

from config import cfg

import attack.config as att_cnf

COLS = [ # How stored and returned, for all probes that were completed
  'id',  # base image id, returned as index
  'trueLab', # original label
  'target', # the attack label attempted
  'success', # if attack was found
  'step', # last step executed
  'highest', # best attack found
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
    now = datetime.datetime.now().strftime(cfg.time_format)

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

  def add(self, inputs: Tuple) -> None:
    """Add data to active probe meta store."""
    self._p_file.write(_M_LINE_FMT.format(
      id=inputs[0], lab=inputs[1], tgt=inputs[2], succ=inputs[3],
      step=inputs[4], highest=100*inputs[5])) # TOOO dict or namespace input

  def get_meta(self, rep: int) -> pd.DataFrame:
    """Return probe metadata, indexed on base image id. Combined across batches.

    Index: id
    Columns: trueLab, target
    """
    # DataFrame for each subdir's metafile
    metas = [pd.read_table(path, sep='\s+', comment='#',)
             for path in self._file_paths(rep, _META_FILE)]
    return pd.concat(metas).set_index('id')

####
# Internal details

_PROBE_LOG = 'probe.log'
"""File where log attempts and grid of success positions."""

_META_FILE = 'probe_meta.txt'
"""Metadata file, within repetition batch subdirectory of attack base."""

_META_FILE_HEADER = """\
# Metadata about probes to find attacks.
#
# Fields are:
# - id: image sequence number within this randomization of validation|test set
# - trueLab:  original image label
# - target: target label attempted
# - success: if attack was found
# - step: last step conducted
# - hightest: best target confidence achieved (or at least the last one...)
#
"""

_M_LINE_FMT = ('{id:6d}    {lab:2d}     {tgt:2d}     {succ:5}'
               '     {step:4d}    {highest:6.2f}\n')
"""Format for metadata line."""

_LOG_IMAGE_FMT = (
  'New image: id {id}, label {lab}, confidence {conf_o:6.4f} -> '
  'target {tgt} confidence {conf_t}')
"""Line used in log file, not really part of probe store.""" # TODO move
