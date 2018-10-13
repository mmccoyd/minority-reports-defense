## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Dataset provides dataset properties. Subclasses do generator (re)creation.

- Init sets: store_base, num_train, train_ratio; saves config.
- Sub classes specialize:
   - properties: name, shape, num_labels, rec_type.
   - Abstract methods: new_generator_factory and load_generator_factory.
- Helpers for subclasses to store config and permutation, and load permutation.
"""

from abc import ABC, abstractmethod
import configparser
import json
import os.path
from typing import Tuple, List

import numpy as np  # for type annotation

import data

_VAL_START_KEY = 'Validation start'

class Dataset(object):
  """Base class for data access, creates randomized generator factories.

  Properties provide basic info about dataset: name, size, labels, etc.
  """
  _name = None # {'MNIST'|'MNIST_TINY'|...}
  _shape = None
  _num_labels = None # {10|10|...}
  _rec_dtype = None

  @property # class property really
  def name(self) -> str:
    """Return name of dataset. For reporting."""
    return self._name

  @property # class property really
  def shape(self) -> Tuple[int, int, int]:
    """Return shape of images. For setting up CNN."""
    return self._shape

  @property # class property really
  def num_labels(self) -> int:
    """Return number of labels used by images. For setting up CNN."""
    return self._num_labels

  @property # class property really
  def rec_dtype(self) -> List:
    """Return list of numpy types of data columns: id, label, image"""
    return self._rec_dtype

  def __init__(self, store_base: str):
    """Save store base, set other instance properties to None."""
    self._store_base = store_base
    self._num_train = None
    self._train_ratio = None

  @property
  def store_base(self) -> str:
    """Store root of where we keep permutation files from generators."""
    return self._store_base

  @property
  def num_train(self) -> int:
    """Number of images in train/validation after any trim. For reporting."""
    return self._num_train

  @property
  def train_ratio(self) -> float:
    """Return what percent of train/validation is train. For reporting."""
    return self._train_ratio


  def new_gen_factory(self, rep: int): # -> GenFactoryBase
    """Return factory to create data generators. Save randomization of data."""
    raise NotImplementedError()

  def load_gen_factory(self, rep: int):
    """Create generator based on rep's permutation file."""
    raise NotImplementedError()

  def _assert_properties(self, gen) -> None:
    """Check that factory and generator's data agree on dataset meta data."""
    assert gen.shape == self.shape, (gen.shape, self.shape)
    assert gen.num_labels == self.num_labels, (gen.num_labels, self.num_labels)
    assert gen.train_ratio == self.train_ratio, (
      gen.train_ratio, self.train_ratio)

  def _save_config(self):
    """Save basic configuration details {name, num_train, train_ratio}."""
    cfg = configparser.ConfigParser()
    print(
      'dataset.py: dataset_name: {}, # train/val: {}, train ration: {}'.format(
        self._name, self._num_train, self._train_ratio), flush=True)
    cfg['Data'] = {'dataset': self._name,
                   'num train/valid': self._num_train,
                   'ratio': str(self._train_ratio),}
    with open(os.path.join(self._store_base, data._DATASET_FILE),
              'w') as configfile:
      cfg.write(configfile)

def _save_permutation(store_base: str, rep: int, dataset_name: str,
                      records, # records: numpy recordset with id field
                      validation_start: int = None) -> None:
  """Save permutation file for data with integer ids, e.g. MNIST."""
  with open(
      os.path.join(store_base,
                   data._PERMUTE_FILE.format(rep=rep)), 'w') as perm_file:
    perm_file.write("Optional validation start, then dataset name followed by "
                    "all image indices, train and validation.\n")
    if validation_start:
      perm_file.write(_VAL_START_KEY + ': ' + str(validation_start) + '\n')
    perm_file.write('Dataset: ' + dataset_name + '\n')
    perm_file.write(json.dumps(records.id.tolist()))

def _load_permutation(store_base: str, rep: int) -> np.ndarray:
  """Read and return permutation from file, with integer ids, e.g. MNIST."""
  with open(
      os.path.join(store_base,
                   data._PERMUTE_FILE.format(rep=rep)), 'r') as perm_file:
    _ = perm_file.readline() # Ignore the comment line

    # Read val_start line and name line, or just name line, ignore name line
    key, val = perm_file.readline().split(':')
    if key == _VAL_START_KEY:
      val_start = val
      perm_file.readline() # Ignore the comment line
    else:
      val_start = None

      # Read permutation
    perm = np.asarray(json.loads(perm_file.readline()))
  return perm, val_start

class GenFactoryBase(ABC):
  """Factory for generators."""

  @abstractmethod
  def train(self):
    """Return generator for train set."""
    pass

  @abstractmethod
  def valid(self):
    """Return generator for validation set."""
    pass

  # also train_batches, valid_batches,

  # later test(),  test_batches
