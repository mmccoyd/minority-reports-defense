## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Builder that saves its permutations to disk, or reads them from it.

Usage:

Initially: Creates and saves permutations, if no save file.
```builder = DatasetBuilderSave(cfg)```

Later: Reloads permutation file, if it exists.
```builder = DatasetBuilderSave(cfg, existing=True')```

"""

import numpy as np
import pandas as pd
import os

import data2.mybuilder

_REP_FILE = 'data_reps.gz'
_CONF_FILE = 'data_config.txt'

class DatasetBuilderSave(data2.mybuilder.DatasetBuilder):
  """
  Saves or restores repetition random indexes to disk.

  Internal:
  saves reps to pandas file 'dataset_reps.gz'
  """
  def __init__(self, cfg: dict, existing: bool = False,  **kwargs):
    # Read data config  # TODO get name, train ratio, special validation start
    # TODO extract name, check agrees if given, use with parent call

    # Parent downloads data, creates repetition indexes for that size data
    super(DatasetBuilderSave, self).__init__(cfg, **kwargs)

    self.save_dir = cfg.data_savedir_lnk if existing else cfg.data_savedir
    rep_path = os.path.join(self.save_dir, _REP_FILE)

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

  def __repr__(self):
    rep = super(DatasetBuilderSave, self).__repr__()
    rep += '  Save dir: {}'.format(self.save_dir)
    return rep
