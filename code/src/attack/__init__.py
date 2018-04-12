## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Factory to create stores for attack images and predictions on them.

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
    self._store_base = store_base
    self._rep = None

  @contextmanager
  def create_repetition(self, rep: int):
    """Create storage for next experiment repetition. Redirect stdout there."""
    self.current_rep = rep
    self._reps_dir = os.path.join(
      self._store_base, _REPS_DIR.format(rep=self.current_rep))
    os.makedirs(self._reps_dir, exist_ok=True)
    os.makedirs(os.path.join(self._reps_dir, _ORIG_DIR), exist_ok=True)

    with open(os.path.join(self._reps_dir, 'log.txt'), 'w') as f:
      with redirect_stdout(f):
        yield

  def save_attack(self, img, id, orig_l, col, row, size, tar_l) -> None:
    """Save attack image to store, under current repetition."""
    # TODO save with confidence
    data.util.save_png(img, os.path.join(
      self._reps_dir,
      _ATTACK_FMT.format(
        id=id, true=orig_l, col=col, row=row, size=size, target=tar_l)))

  def save_orig(self, img, id, orig_l) -> None:
    """Save original image to store, under current repetition."""
    data.util.save_png(img, os.path.join(
      self._reps_dir, _ORIG_DIR, _ORIG_FMT.format(id=id, true=orig_l)))

  def load_gen_attacks(self, rep: int):
    """Create generator based on attack images."""
    return data.generatordir.GenFactoryDir(
      os.path.join(self._store_base, str(rep))) # TODO This is wrong




###
# Internal storage details

_REPS_DIR = 'attacks{rep}'
"""Under attacks store base: directories for each experiment repetition results.
   So ../results/attacks_<timestamp>_<args>/attacks0/"""

_ATTACK_FMT = 'id{id}_true{true}_row{row}_col{col}_size{size}_target{target}'
"""Under REPS_DIR: File format of attack files."""

# pylint: disable=anomalous-backslash-in-string
_ATTACK_RE = re.compile(
  "^id(\d+)_true(\d+)_row(\d+)_col(\d+)_size(\d+)_target(\d+)$")
"""Under REPS_DIR: RE to get attack data from file name."""

_ORIG_DIR = 'orig'
"""Under REPS_DIR: Default folder for original images."""

_ORIG_FMT = 'id{id}_true{true}'
"""Under ORIG_DIR: Format of original images files."""
