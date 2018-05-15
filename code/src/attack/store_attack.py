## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

from contextlib import contextmanager, redirect_stdout
import os.path

import data.util
import data.generatordir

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
