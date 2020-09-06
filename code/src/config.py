## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Common configuration defaults, particularly for passing between modules.
"""
import datetime
import os
import types  # for SimpleNamespace
from typing import Tuple

import yaml

CFG_BASE_FILE = 'config_base.cfg'
CFG_FILE = 'config.cfg'


class Config(types.SimpleNamespace):
  """Config settings from file, plus data-time, with some path construction."""

  def __init__(self, **kwargs):
    super(self.__class__, self).__init__(**kwargs)
    self.update()

  def update(self):
    "Update derived configs."""  # TODO make properties, except the time now...

    # Time
    self.now = datetime.datetime.now().strftime(self.time_format)

    # Dataset, client_class, train_use_occlude, occlude from string
    (client_model_name, dataset_size, model_size, train_use_occlude, patch,
     occlude,
     stride) = (self.core.split(':'))
    self.dataset = client_model_name.split('.')[0]
    self.client_model_name = 'client_model.' + client_model_name
    self.data_image_size = int(dataset_size)
    self.model_input_size = int(model_size)
    self.train_use_occlude = train_use_occlude == 'True'
    self.patch = int(patch)
    self.occlude = int(occlude)
    self.stride = int(stride)

    # Convinient
    self.client_model_class = client_model_name.split('.')[-1]

    # Results base to include model
    self.results_base = self.results_base_fmt.format(self)

    # Data dirs
    # Subdir with datatime
    self.data_savedir = os.path.join(
        self.results_base, self.data_results_subdir_fmt).format(self)
    # Link for future use
    self.data_savedir_lnk = os.path.join(self.results_base, self.store_base)

    # Model dirs
    # Sub dir with time
    self.model_subdir = self.model_subdir_fmt.format(self)
    # Complete path
    self.model_savedir_new = os.path.join(
      self.results_base, self.store_base, self.model_subdir)
    # Link to for future use
    self.model_savedir_lnk = os.path.join(self.results_base, self.model_base)

    # Plots
    self.plots_benign = os.path.join(
      self.model_savedir_lnk, self._plots_benign)
    self.plots_attack = os.path.join(
      self.results_base, self.store_base, self.model_subdir, self._plots_attack)

    # Target sub dir (w/o time as just one random choice based on model)
    self.target_base = os.path.join(self.model_savedir_lnk, self.target_subdir)


    # Attack subdir with time
    self.attack_base = os.path.join(self.model_savedir_lnk,
                                  self.attack_base_fmt.format(self))

  def __str__(self):
    """Show some key attributes."""
    return (self.__class__.__qualname__ + ':\n'
            f'  Time: {self.now}\n'
            f'  Data: {self.data_savedir}\n'
            f'  Model: {self.model_savedir_new}\n'
            f'  Target: {self.target_base}\n'
            f'  Attack: {self.attack_base}')


# Read base config file
with open(CFG_BASE_FILE) as ymlfile:  # gives dict of strings, ints, bools
  cfg = yaml.safe_load(ymlfile)
# Read higher level config file
with open(CFG_FILE) as ymlfile:  # gives dict of strings, ints, bools
  cfg_add = yaml.safe_load(ymlfile)
  cfg.update(cfg_add)
# Create config object
cfg = Config(**cfg)



###### OLD STUFF TO GET RID OF #######

# Cross stuff

DEFAULT_CROSS_VALIDATION = 'grids_validation_cross.npz'
"""Under grids base, the cross file for validation sets."""

DEFAULT_CROSS_ATTACK = 'grids_attacks_cross.npz'
"""Under grids base, the cross file for attack sets."""


# Vote stuff
def vote_start_end(attack_pos: int, vote_size) -> Tuple[int, int]:
  """(start, end) of vote top/left that cover attack at pos top/left."""
  return attack_pos - vote_size + 1, attack_pos + 1


# Plot/Report stuff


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
