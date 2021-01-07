## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Builder saves config to disk, or reads it from it."""

import configparser
import os
from types import SimpleNamespace

import data.builder2

class DatasetBuilderSave(data.builder2.DatasetBuilder):
  """Save config data to disk.

  No method changes beyond constructor.

  Usage:
  ```
  builder = DatasetBuilderSave(cfg)   # Initially
  builder = DatasetBuilderSave(cfg, existing=True')  # Later to reload
  ```

  Internal:
  Saves config to configparser _CONF_FILE.

  Before tfds had repeatable splits, this saved randomized reorderings for
  each repetition we expected to use. Now there is little left to do.
  """
  def __init__(self,
               dataset_name: str,
               image_size: int,
               cfg: SimpleNamespace,
               existing: bool = False, **kwargs):
    """Saves config to disk, or restores them.

    Args:
    - existing : bool - whether new or existing
    - cfg.data_savedir : str - where store if new
    - cfg.cfg.data_savedir_lnk : str - where read from if existing
    - plus parrent cfg or keyword use
    """
    # Read data config  # TODO get name, train ratio, special validation start
    # TODO extract name, check agrees if given, use with parent call

    # Parent downloads data
    super().__init__(dataset_name, image_size, **kwargs)

    # Paths
    if existing:  # trim the link for readability
      self.save_dir = os.path.relpath(os.path.realpath(cfg.data_savedir_lnk))
    else:
      self.save_dir = cfg.data_savedir

    # Save config
    if not existing:  # create save dir, save the config
      os.makedirs(self.save_dir, exist_ok=True)
      self._save_config()

  def __repr__(self):
    return (super().__repr__() +
            f'  Save dir: {self.save_dir}')

  def _save_config(self):
    """Save basic configuration details {name}."""
    cfg = configparser.ConfigParser()
    cfg['Data'] = {
      'dataset': self.name,
      'splits': super().split_description,
    }
    with open(os.path.join(self.save_dir, _CONF_FILE), 'w') as configfile:
      cfg.write(configfile)

_CONF_FILE: str = "data_config.txt"
