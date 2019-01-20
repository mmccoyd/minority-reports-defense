## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Access to GenFactoryDir, by repetition, to get meta and image data.
"""

from collections import namedtuple
from contextlib import contextmanager
import os.path
import re
from typing import Tuple

import pandas as pd

from config import TIME_FORMAT

import data.util
import attack.generatordir
import attack.config as att_cnf

# Sceme for own storage of meta data.
# Generator API uses its own version!
ATTACK_COLS = [ # How stored/returned from meta file
  # Base image
  ('id', 'u2'),  # image id
  ('trueLab', 'u1'), # original label

  # Target label
  ('target', 'u1'),

  # Attack image meta
  ('size', 'u1'),
  ('row', 'u1'),
  ('col', 'u1'),
  ('conf', 'f2'),
]


COLS = [
  'id', 'trueLab',
  'target',
  'size', 'row', 'col', 'conf']

DEBUG = False

class AttackStore(object):
  """Access point returned to user."""

  def __init__(self, store_base: str):
    self._store_base = store_base # top level directory where we store our data
    self._rb_dir = None  # sub directory for that repetition
    self._meta_file  = None # log of attacks found, within a repetition
    if DEBUG:
      print('\nAttack Store: ', os.path.realpath(store_base))

  @contextmanager
  def start(self, probe_store):
    """Start store metadata file for attacks, in probe_stores rep store."""
    self._rb_dir = probe_store._rb_dir  # save dir
    # start meta file
    with open(os.path.join(self._rb_dir, _META_FILE),
              'w', buffering = 1) as self._meta_file:
      self._meta_file.write(_META_FILE_HEADER)
      self._meta_file.write('   '.join(COLS) + '\n')
      yield

  def save_attack(self, img, id, orig_l, size, row, col, tar_l, conf) -> None:
    """Save attack image to store, under current repetition."""
    # TODO save with confidence
    data.util.save_png_color(img, os.path.join(
      self._rb_dir,
      att_cnf._ATTACK_DIR,
      _ATTACK_FMT.format(
        id=id, true=orig_l, row=row, col=col, size=size, target=tar_l,
        conf=int(conf * 10000))))
    self._meta_file.write(
      _META_FILE_LINE.format(
        id=id, orig_l=orig_l, size=size, row=row, col=col, tar_l=tar_l,
        conf=conf))

  def save_orig(self, img, id, orig_l) -> None:
    """Save original image to store, under current repetition."""
    data.util.save_png_color(img, os.path.join(
      self._rb_dir, att_cnf._ORIG_DIR, _ORIG_FMT.format(id=id, true=orig_l)))

  def get_meta(self, rep: int) -> pd.DataFrame:
    """Return attack metadata, indexed on base image id; _META_FIELDS"""
    # Subdir matches for rep
    sub_dirs = sorted([entry.name for entry in os.scandir(self._store_base)
                       if entry.is_dir()])
    rep_dirs = (dir_match.group(0)
                for dir_match in map(att_cnf._REPS_DIR_RE.search, sub_dirs)
                if dir_match and int(dir_match.group(4)) == rep)
    # Metafile paths
    meta_paths = [os.path.join(self._store_base, rep_dir, _META_FILE)
                  for rep_dir in rep_dirs]

    # DataFrame for each subdir
    metas = [
      pd.read_table(
        path, names=_META_FIELDS, sep='\s+', header=None, comment='#',)
      for path in meta_paths]
    return pd.concat(metas).set_index('id')

  def load_gen_attacks(self, rep: int):
    """Create generator for meta data and images."""
    size=10
    conf='3.75'
    now='20181129_072812'
    return attack.generatordir.GenFactoryDir(
      os.path.join(self._store_base, _REPS_DIR.format(
        size=size, conf=conf, now=now, rep=rep)))

def parse_file_name(name: str) -> Tuple[int, int, int, int, int]:
  """From attack image file name return: (id, true, target, size, row, col)"""
  match = _ATTACK_RE.match(name)
  if not match:
    raise ValueError("File name not expected pattern", name)
  return match.groups()


_ORIG_FMT = 'id{id}_true{true}'
"""Under ORIG_DIR: Format for saving original images."""

_META_FIELDS = ['id', 'trueLab', 'target', 'size', 'row', 'col', 'confidence']
"""Column names of meta DataFrame."""

_META_FILE = 'attack_meta.txt'
"""File listing attacks as created, creates an ordering for them."""

_META_FILE_HEADER = """\
# Attack image metadata:
#
# Fields are:
#   base image:
#     id, trueLab
#   attack:
#     target, size, row, col, conf
#
"""
"""Descriptive header line for attack meta data file."""

_META_FILE_LINE = (
  '{id: >5}     {orig_l: >2}      '
  '{tar_l: >2}    {size: >2}  {row: >2}   {col: >2}  {conf:6.4f}\n')
"""Detail line for attack meta data file."""

_ATTACK_FMT = (
  'id{id}_true{true}_target{target}_size{size}_row{row}_col{col}_conf{conf}')
"""Under REPS_DIR: Save file format of attack files."""

# pylint: disable=anomalous-backslash-in-string
_ATTACK_RE = re.compile(
  "^id(\d+)_true(\d+)_target(\d+)_size(\d+)_row(\d+)_col(\d+).*$")
"""Under REPS_DIR: RE to get attack data from image file name."""
