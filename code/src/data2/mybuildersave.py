## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Builder that saves its permutations to disk, or reads them from it.

Usage:

Initially: Creates and saves permutations, if no save file.
```builder = DatasetBuilderSave(
     name='mnist', save_dir='dir_no_save_file')```

Later: Reloads permutation file, if it exists.
```builder = DatasetBuilderSave(
     name='mnist', save_dir='dir_with_save_file')```

"""

import gzip
import numpy as np
import pandas as pd
import os

import data2.mybuilder2

_REP_FILE = 'data_reps.gz'
_CONF_FILE = 'data_config.txt'

class DatasetBuilderSave(data2.mybuilder2.DatasetBuilder):
  """
  Saves or restores repetition random indexes to disk.

  Internal:
  saves reps to pandas file 'dataset_reps.gz'
  """
  def __init__(self, *, name: str = None, save_dir: str = '.', **kwargs):
    # Read data config  # TODO get name, train ratio, special validation start
    # TODO extract name, check agrees if given, use with parent call

    # Parent downloads data, creates repetition indexes for that size data
    super(DatasetBuilderSave, self).__init__(name, **kwargs)

    self.save_dir = save_dir
    rep_path = os.path.join(save_dir, _REP_FILE)

    # If save file exists, use its reps to replace those created by parent.
    if os.path.isfile(rep_path):
      self.rep_idxs = np.transpose(pd.read_csv(rep_path).to_numpy())

    # if no save file, create one, save the reps created by parent
    else:
      os.makedirs(self.save_dir, exist_ok=True)
      pd.DataFrame(np.transpose(self.rep_idxs)).to_csv(rep_path, index=False)

  def __repr__(self):
    rep = super(DatasetBuilderSave, self).__repr__()
    rep += '  Save dir: {}'.format(self.save_dir)
    return rep
