## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Common configuration defaults, particularly for passing between modules.
"""
from collections import namedtuple
import os.path
from typing import Tuple

import yaml

CFG_FILE = 'config.cfg'

# Read and provide config file settings
with open(CFG_FILE) as ymlfile:
  cfg = yaml.load(ymlfile)
cfg = namedtuple('Cfg', cfg.keys())(*cfg.values())



PATCH_SIZE = 10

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
#PLOTS_BENIGN = os.path.join(RESULTS_BASE, 'plots/benign')
#PLOTS_ATTACK = os.path.join(RESULTS_BASE, 'plots/attack')


######  GTSRB Dataset Configurations.  #####
# Path to train and test sets.
#PATH_DATA_DIR = os.path.abspath(os.path.join(__file__, '/../../../data'))
#print('config PATH_DATA_DIR', PATH_DATA_DIR, flush=True)

#####  GTSRB Model Parameters.  #####
# Top Models Base and Dir
DEFAULT_GTSRB_MODELSBASE = '../../results/gtsrb_models'
"""Directory under which all models are stored."""

DEFAULT_GTSRB_MODELS = os.path.join(DEFAULT_GTSRB_MODELSBASE,
                                    'models')
"""The default saved models dir. Likely a symlink to a more complex name.
   So ../results/gtsrb_models/models/"""
