## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Common configuration defaults, particularly for passing between modules.
"""
import os.path
import re
from typing import Tuple

TIME_FORMAT = "%Y%m%d_%H%M%S"  # YYYYMMDD_HHMMSS

STICKER_SIZE = 6

RESULTS_BASE = '../../results'
"""Where result files live. Based on running from code/src/."""


# Data, under top results directory for set of experiments
DATA_DATASET_FILE = 'dataset.conf'
"""Dataset, trim, and train ratio."""

DATA_PERMUTE_FILE = 'dataset{rep}'
"""Permutation indexes of data."""

# Grid stuff

DEFAULT_GRIDSBASE = os.path.join(RESULTS_BASE, 'predicts')
"""Directory under which all predictions are stored."""

DEFAULT_GRIDS_VALIDATION = 'grids_validation.npz'
"""Under grids base, the prediction file for validation sets."""

DEFAULT_GRIDS_ATTACK = 'grids_attacks.npz'
"""Under grids base, the prediction file for attack sets."""


# Cross stuff

DEFAULT_CROSS_VALIDATION = 'grids_validation_cross.npz'
"""Under grids base, the cross file for validation sets."""

DEFAULT_CROSS_ATTACK = 'grids_attacks_cross.npz'
"""Under grids base, the cross file for attack sets."""



# Vote stuff

VOTE_SIZE = 3

def vote_start_end(attack_pos: int, vote_size) -> Tuple[int, int]:
  """(start, end) of vote top/left that cover attack at pos top/left."""
  return attack_pos - vote_size + 1, attack_pos + 1


# Plot/Report stuff

PLOTS_VALIDATION = os.path.join(RESULTS_BASE, 'plots/validation')
PLOTS_ATTACKS = os.path.join(RESULTS_BASE, 'plots/attacks')




# Attack stuff
DEFAULT_ATTACKBASE = os.path.join(RESULTS_BASE, 'attacks')
"""Directory under which all attacks are stored."""

DEFAULT_ATTACKS_DIR = 'attacks'
"""Under attacks base: Default name for attacks saved."""

ATTACK_FMT = 'id{id}_true{true}_row{row}_col{col}_size{size}_target{target}'
"""File format of attack files."""

# pylint: disable=anomalous-backslash-in-string
ATTACK_RE = re.compile(
  "^id(\d+)_true(\d+)_row(\d+)_col(\d+)_size(\d+)_target(\d+)$")
"""RE to get attack data from file name."""

DEFAULT_ATTACKS_ORIG_DIR = 'orig'
"""Under attacks dir: Default folder for original images."""

ORIG_FMT = 'id{id}_true{true}'

DEFAULT_ATTACKS = os.path.join(DEFAULT_ATTACKBASE, DEFAULT_ATTACKS_DIR)
"""The default saved attacks dir. Likely a symlink to a more complex name.
   So ../results/attacks/attacks/"""
