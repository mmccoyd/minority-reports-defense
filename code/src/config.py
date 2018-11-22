## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Common configuration defaults, particularly for passing between modules.
"""
import os.path
from typing import Tuple

TIME_FORMAT = "%Y%m%d_%H%M%S"  # YYYYMMDD_HHMMSS

STICKER_SIZE = 6

RESULTS_BASE = '../../results'
RESULTS_BASE = '../../results_gtsrb'
"""Where result files live. Based on running from code/src/.
Hard code whether ../../results or ../../results/gtsrb.g
"""

"""Where gtsrb result files live. Based on running from code/src/."""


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


######  GTSRB Dataset Configurations.  #####

# Path to train and test sets.
PATH_DATA_DIR = os.path.abspath(os.path.join(__file__, '/../../../data'))
print('config PATH_DATA_DIR', PATH_DATA_DIR, flush=True)

#####  GTSRB Model Parameters.  #####
# Top Models Base and Dir
DEFAULT_GTSRB_MODELSBASE = '../../results/gtsrb_models'
"""Directory under which all models are stored."""

DEFAULT_GTSRB_MODELS = os.path.join(DEFAULT_GTSRB_MODELSBASE,
                                    'models')
"""The default saved models dir. Likely a symlink to a more complex name.
   So ../results/gtsrb_models/models/"""
