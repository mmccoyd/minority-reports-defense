## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Stores attack meta data and images.
Predictions go in the same directory but use the prediction package API.
"""

import re

import attack.store_target
import attack.store_attack

DEFAULT_STORE_BASE_ATTACK = 'store_base_attack'
"""Default store name where attacks are stored. Should be under RESULTS_BASE."""

def get_target_store(store_base: str):
  """Factory for target store."""
  return attack.store_target.PredTargetStore(store_base)

def get_store(store_base: str):
  """Factory for attack store."""
  return store_attack.AttackStore(store_base)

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
  " [attack: target, size, row, col, confidence]\n")
"""Descriptive header line for attack meta data file."""

_META_FILE_LINE = (
  '{id: >5} {orig_l} '
  '{tar_l} {size: >2} {row: >2} {col: >2} {conf:6.4f}\n')
"""Detail line for attack meta data file."""

_ATTACK_FMT = ('id{id}_true{true}_target{target}_size{size}_row{row}_col{col}'
               '_conf{conf}')
"""Under REPS_DIR: Save file format of attack files."""

# pylint: disable=anomalous-backslash-in-string
_ATTACK_RE = re.compile(
  "^id(\d+)_true(\d+)_target(\d+)_size(\d+)_row(\d+)_col(\d+).*$")
"""Under REPS_DIR: RE to get attack data from file name."""
