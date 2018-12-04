## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
GTSRB generator (re)creation, with consistent permutation of data.

The store for data.

- Specializes:
  - properties: name, shape, num_labels, and rec_type.
  - methods: new_generator_factory and load_generator_factory.

GTSRB train ratio will be rounded as needed to keep tracks together.
Also, when using stored reps, ratio and val split must roughly agree.
"""

import numpy as np
import os.path

import data.dataset
import data.generator_gtsrb
import data.set_gtsrb

DEBUG = True

class DatasetGtsrb(data.dataset.Dataset):
  """GTSRB dataset that makes randomized generator factories."""
  _name = data.set_gtsrb.NAME
  _shape = data.set_gtsrb.SHAPE
  _num_labels = data.set_gtsrb.NUM_LABELS
  _rec_type = data.set_gtsrb.REC_TYPE

  def __init__(self, store_base: str,
               trim: int = None,
               save: bool = False,):
    """Set dataset properties. Store trim."""
    if DEBUG:
      print('dataset_gtsrb.py args:', store_base, trim, save, flush=True)

    super().__init__(store_base)

    self._num_train = data.set_gtsrb.NUM_TRAIN if not trim else trim

    if save:
      self._save_config()

  def new_gen_factory(self, rep: int): # -> GenFactoryBase
    """Create generators for training. Save randomization of data."""
    # Create with dataset. Pass set_XX.load results to GenFactory.__init__
    (x_train, y_train, track_train), (_x_test, _y_test, _track_test) = (
      data.set_gtsrb.load_data(self._num_train))
    gen_fact = data.generator_gtsrb.GenFactory(x_train, y_train,
                                               track_train,
                                               self._rec_type,)
    # Randomize and save permutation
    gen_fact.split_and_randomize()
    data.dataset._save_permutation(
      self._store_base, rep, self._name, gen_fact.records, gen_fact.valid_start)
    self._debug_log_perm_tracks(rep, gen_fact.records, gen_fact.valid_start)

    # TODO fix - fails if do trim self._assert_properties(gen_fact)
    return gen_fact

  def _debug_log_perm_tracks(self, rep, records, valid_start):
    """Log tracks by class before and after validation start."""
    train, valid = records[:valid_start], records[valid_start:]
    with open(os.path.join(
        self._store_base, _LOG_TRACKS.format(rep=rep)), 'w') as log:
      log.write(_LOG_TRACKS_HEADER)
      for cls in np.unique(records.trueLab):
        train_tr = np.unique(train.track[train.trueLab == cls])
        valid_tr = np.unique(valid.track[valid.trueLab == cls])
        tra, val = (np.array2string(train_tr, max_line_width=200),
                    np.array2string(valid_tr, max_line_width=200))
        log.write('{:2d}  {:100}  {:40}\n'.format(cls, tra, val))

  def load_gen_factory(self, rep: int):
    """Create generator based on rep's permutation file."""
    # Get permutation and validation start
    perm, val_start = data.dataset._load_permutation(self._store_base, rep)

    # Create with dataset and permutation
    (x_train, y_train, track_train), (_x_test, _y_test, _track_test) = (
      data.set_gtsrb.load_data(self._num_train))
    gen_fact = data.generator_gtsrb.GenFactory(x_train, y_train,
                                               track_train,
                                               self._rec_type,)
    gen_fact.split_and_randomize(np.array(perm), val_start)

    # TODO self._assert_properties(gen_fact)
    return gen_fact


###
# Internals

_LOG_TRACKS = 'dataset{rep}_debug_tracks'
"""Log file with track separation within each class."""

_LOG_TRACKS_HEADER = """\
# Which tracks are in train or validation for this randomization of data.
#
# Just for easy information and sanity check, not reread.
#
# Fields are: class, tracks in train, tracks in validation
#
#C  Train                                                Validation
"""
