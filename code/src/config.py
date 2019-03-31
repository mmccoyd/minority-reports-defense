## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Common configuration defaults, particularly for passing between modules.
"""
import datetime
import os.path
import types  # for SimpleNamespace
from typing import Tuple

import yaml

CFG_FILE = 'config.cfg'

# SimpleNamespace from cfg file
with open(CFG_FILE) as ymlfile:
  cfg = yaml.load(ymlfile)  # gives dict of strings, ints, bools
cfg = types.SimpleNamespace(**cfg)

# Add Current time


# Add derived properties
def update(self):
  "Update derived configs."""  # TODO make properties

  # Time
  cfg.now = datetime.datetime.now().strftime(cfg.time_format)
  print('\n{}'.format(cfg.now), flush=True)

  # Data subdir with time
  self.data_savedir = os.path.join(
      self.results_base, self.data_results_subdir_fmt).format(self)
  # Sym link for future use
  self.data_savedir_lnk = os.path.join(self.results_base, self.store_base)

  # Model sub dir with time
  self.model_subdir = self.model_subdir_fmt.format(self)
  # As complete path
  self.model_savedir_new = os.path.join(
    self.results_base, self.store_base, self.model_subdir)
  # Sym link to for future use
  self.model_savedir_lnk = os.path.join(self.results_base, self.model_base)


  # Target sub dir (w/o time as just one random choice based on model)
  self.target_base = os.path.join(self.model_savedir_lnk, self.target_subdir)


  # Attack subdir with time
  self.attack_base = os.path.join(self.model_savedir_lnk,
                                  self.attack_base_fmt.format(self))

cfg.update = types.MethodType(update, cfg)
cfg.update()





###### OLD STUFF TO GET RID OF #######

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
