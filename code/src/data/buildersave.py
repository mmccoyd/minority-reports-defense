## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Builder saves its permutations and config to disk, or reads them from it."""

import configparser
import os

import numpy as np
import pandas as pd # read csv or save DataFrame rep file

import data.builder

class DatasetBuilderSave(data.builder.DatasetBuilder):
  """Saves or restores repetition random indexes to disk.

  No method changes beyond constructor.

  Usage:
  ```
  builder = DatasetBuilderSave(cfg)   # Initially
  builder = DatasetBuilderSave(cfg, existing=True')  # Later to reload
  ```

  Internal:
  Saves reps to pandas file _REP_FILE, config to configparser _CONF_FILE.
  """
  def __init__(self, cfg: dict, existing: bool = False, **kwargs):
    """Saves config and permutations to disk, or restores them.

    Args:
    - existing : bool - whether new or existing
    - cfg.data_savedir : str - where store if new
    - cfg.cfg.data_savedir_lnk : str - where read from if existing
    - plus parrent cfg or keyword use
    """
    # Read data config  # TODO get name, train ratio, special validation start
    # TODO extract name, check agrees if given, use with parent call

    # Parent downloads data, creates repetition indexes for that size data
    super(DatasetBuilderSave, self).__init__(cfg, **kwargs)

    # Paths
    if existing:  # trim the link for readability
      self.save_dir = os.path.relpath(os.path.realpath(cfg.data_savedir_lnk))
    else:
      self.save_dir = cfg.data_savedir
    rep_path = os.path.join(self.save_dir, _REP_FILE)

    # Save or restore
    if existing:
      # If save file exists, use its reps to replace those created by parent.
      if os.path.isfile(rep_path):
        loaded = np.transpose(pd.read_csv(rep_path).to_numpy())
        # Check requested reps are present in loaded reps
        if len(loaded) < len(self.rep_idxs):
          raise ValueError(
            'reps asked ({}) are more than reps stored earlier ({})'.format(
              len(self.rep_idxs), len(loaded)))
        self.rep_idxs = loaded
      else:
        raise ValueError('existing claimed, but not at {}'.format(rep_path))

    else: # create save dir, save the reps created by parent
      os.makedirs(self.save_dir, exist_ok=True)
      pd.DataFrame(np.transpose(self.rep_idxs)).to_csv(rep_path, index=False)
      self._save_config()

  def __repr__(self):
    return (super(DatasetBuilderSave, self).__repr__() +
            f'  Save dir: {self.save_dir}')

  def _save_config(self):
    """Save basic configuration details {name, train_ratio}."""
    cfg = configparser.ConfigParser()
    cfg['Data'] = {'dataset': self.name,
                   'ratio': str(self.train_ratio),
                   'seeds': self.data_seeds}
    with open(os.path.join(self.save_dir, _CONF_FILE), 'w') as configfile:
      cfg.write(configfile)

_REP_FILE: str = 'data_reps.gz'
_CONF_FILE: str = 'data_config.txt'
