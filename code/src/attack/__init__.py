## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Stores attack meta data and images.
Predictions go in the same directory but use the prediction package API.
"""

from contextlib import contextmanager, redirect_stdout
import re
import os.path

import data.util
import data.generatordir


DEFAULT_STORE_BASE_ATTACK = 'store_base_attack'
"""Default store name where all attacks are stored. Likely under RESULTS_BASE"""

def get_store(store_base: str):
  """Factory for attack store."""
  return AttackStore(store_base)

class AttackStore(object):
  """Access point returned to user."""

  def __init__(self, store_base: str):
    self._store_base = store_base # top level directory where we store our data
    self._current_rep = None  # repetition we are working on
    self._reps_dir = None  # sub directory for that repetition
    self._attack_meta_file  = None # log of attacks found, within a repetition

  @contextmanager
  def create_repetition(self, rep: int):
    """Create storage for next experiment repetition. Redirect stdout there."""
    self.current_rep = rep
    self._reps_dir = os.path.join(
      self._store_base, _REPS_DIR.format(rep=self.current_rep))
    os.makedirs(self._reps_dir, exist_ok=True)
    os.makedirs(os.path.join(self._reps_dir, _ORIG_DIR), exist_ok=True)
    with open(os.path.join(
        self._reps_dir, _META_FILE.format(rep=rep)),
              'w', buffering = 1) as self._attack_meta_file:
      self._attack_meta_file.write(_META_FILE_HEADER)

      with open(os.path.join(self._reps_dir, 'attack_log.txt'), 'w') as f:
        with redirect_stdout(f):
          yield

  def save_attack(self, img, id, orig_l, size, row, col, tar_l, conf) -> None:
    """Save attack image to store, under current repetition."""
    # TODO save with confidence
    data.util.save_png(img, os.path.join(
      self._reps_dir,
      _ATTACK_FMT.format(
        id=id, true=orig_l, row=row, col=col, size=size, target=tar_l,
        conf=int(conf * 10000))))
    self._attack_meta_file.write(
      _META_FILE_LINE.format(id=id, orig_l=orig_l,
                               size=size, row=row, col=col, tar_l=tar_l,
                               conf=conf))

  def save_orig(self, img, id, orig_l) -> None:
    """Save original image to store, under current repetition."""
    data.util.save_png(img, os.path.join(
      self._reps_dir, _ORIG_DIR, _ORIG_FMT.format(id=id, true=orig_l)))

  def load_gen_attacks(self, rep: int):
    """Create generator based on attack images."""
    return data.generatordir.GenFactoryDir(
      os.path.join(self._store_base, _REPS_DIR.format(rep=rep)))


###
# Internal storage details

_LOG_FILE = 'log.txt'
"""Log of standard out during repetition of experiment to find attacks."""

_REPS_DIR = 'attacks{rep}'
"""Under STORE_BASE_ATTACK: directories for each experiment repetition results.
   So ../results/attacks_<timestamp>_<args>/attacks0/"""

_ORIG_DIR = 'orig'
"""Under REPS_DIR: Default folder to save original images of attacks."""

_ORIG_FMT = 'id{id}_true{true}'
"""Under ORIG_DIR: Format for saving original images."""

_META_FILE = 'attack_meta{rep}'
"""File listing attacks as created, creates an ordering for them."""

_META_FILE_HEADER = (
  "Attack image metadata:\n"
  " [base image: id, true label]"
  " [attack: size, row, col, target, confidence]\n")
"""Descriptive header line for attack meta data file."""

_META_FILE_LINE = (
  '{id: >5} {orig_l} '
  '{size: >2} {row: >2} {col: >2} {tar_l} {conf:6.4f}\n')
"""Detail line for attack meta data file."""

_ATTACK_FMT = ('id{id}_true{true}_size{size}_row{row}_col{col}'
               '_target{target}_conf{conf}')
"""Under REPS_DIR: Save file format of attack files."""

# pylint: disable=anomalous-backslash-in-string
_ATTACK_RE = re.compile(
  "^id(\d+)_true(\d+)_size(\d+)_row(\d+)_col(\d+)_target(\d+).*$")
"""Under REPS_DIR: RE to get attack data from file name."""

_PRED_RANGE_FILE = 'data_predict_range{rep}'
