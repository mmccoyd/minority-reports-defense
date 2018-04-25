## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>,
##                          Neil Shah <neilshah430@berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Classes for access to dataset information and randomized generator creation.
"""

from abc import ABC, abstractmethod
import configparser
import json
import os.path
import numpy as np  # for type annotation
from typing import Tuple, List

import data

# MNIST
import data.set_mnist as mnist
import data.generator  # also for tinymnist

# TinyMNIST
import data.set_tinymnist as tinymnist

# GTSRB
import data.set_gtsrb as gtsrb
import data.generatorgtsrb


# Prediction
import data.set_mnist_pred as mnistpred
import prediction
import data
#import attack
import numpy as np
import hinton_predict

class Dataset(object):
  """Base class for data access, creates randomized generator factories.

  Properties provide basic info about dataset: name, size, labels, etc.
  """
  _name = None # {'MNIST'|'TINYMNIST'|...}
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
    return self._rec_type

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

  def _assert_properties(self, gen) -> None:
    """Check that factory and generator's data agree on dataset meta data."""
    assert gen.shape == self.shape, (gen.shape, self.shape)
    assert gen.num_labels == self.num_labels, (gen.num_labels, self.num_labels)
    assert gen.train_ratio == self.train_ratio, (
      gen.train_ratio, self.train_ratio)

  def _save_config(self):
    """Save basic configuration details {name, num_train, train_ratio}."""
    cfg = configparser.ConfigParser()
    print('dataset', self._name, self._num_train, self._train_ratio)
    cfg['Data'] = {'dataset': self._name,
                   'num train/valid': self._num_train,
                   'ratio': str(self._train_ratio),}
    with open(os.path.join(self._store_base, data._DATASET_FILE),
              'w') as configfile:
      cfg.write(configfile)

class DatasetMnist(Dataset):
  """MNIST Dataset that makes randomized generator factories."""
  _name = mnist.NAME
  _shape = mnist.SHAPE
  _num_labels = mnist.NUM_LABELS
  _rec_type = mnist.REC_TYPE

  def __init__(self, store_base: str,
               trim: int = None, ratio: float = None,
               save: bool = False):
    """Set dataset properties. Store trim."""
    super().__init__(store_base)
    self._num_train = mnist.NUM_TRAIN if not trim else trim
    self._train_ratio = 0.9 if not ratio else ratio
    if save:
      self._save_config()

  def new_gen_factory(self, rep: int): # -> GenFactoryBase
    """Create generators for training. Save randomization of data."""
    # Create with dataset
    (x_train, y_train), (_x_test, _y_test) = mnist.load_data(self._num_train)
    gen_fact = data.generator.GenFactory(x_train, y_train, self._rec_type)

    # Randomize and save permutation
    gen_fact.randomize()
    _save_permutation(self._store_base, rep, self._name, gen_fact.records)

    self._assert_properties(gen_fact)
    return gen_fact

  def load_gen_factory(self, rep: int):
    """Create generator based on rep's permutation file."""
    # Get permutation
    perm = _load_permutation(self._store_base, rep)

    # Create with dataset and permutation
    (x_train, y_train), (_x_test, _y_test) = mnist.load_data(self._num_train)
    gen_fact = data.generator.GenFactory(x_train, y_train, self._rec_type,
                                         train_ratio=self._train_ratio)
    gen_fact.randomize(np.array(perm))

    self._assert_properties(gen_fact)
    return gen_fact

def _save_permutation(store_base: str, rep: int, dataset_name: str,
                      records) -> None: # records: numpy recordset with id field
  """Save permutation file for data with integer ids, e.g. MNIST."""
  with open(
    os.path.join(store_base,
                 data._PERMUTE_FILE.format(rep=rep)), 'w') as perm_file:
    perm_file.write("Dataset name followed by "
                   "all image indices, train and validation.\n")
    perm_file.write('Dataset: ' + dataset_name + '\n')
    perm_file.write(json.dumps(records.id.tolist()))

def _load_permutation(store_base: str, rep: int) -> np.ndarray:
  """Read and return permutation from file, with integer ids, e.g. MNIST."""
  with open(
    os.path.join(store_base,
                 data._PERMUTE_FILE.format(rep=rep)), 'r') as perm_file:
    _ = perm_file.readline() # Ignore the comment line
    _ = perm_file.readline() # Ignore the name line
    perm = np.asarray(json.loads(perm_file.readline()))
  return perm

class DatasetTinyMnist(Dataset):
  """Tiny MNIST dataset that makes randomized generator factories."""
  _name = tinymnist.NAME  # should be class
  _shape = tinymnist.SHAPE  # should be class
  _num_labels = tinymnist.NUM_LABELS  # should be class
  _rec_type = tinymnist.REC_TYPE  # should be class

  def __init__(self, store_base: str,
               save: bool = False, trim: int = None, ratio: float = None):
    """Set defaulted dataset properties. Store trim."""
    super().__init__(store_base)
    self._num_train = tinymnist.NUM_TRAIN if not trim else trim
    self._train_ratio = 0.9 if not ratio else ratio
    if save:
      self._save_config()

  @staticmethod
  def _down_sample_images(images: np.ndarray) -> np.ndarray:
    """Pick every few pixels from center area, returning smaller images."""
    return images[:, 4:24:3, 4:24:3]

  def new_gen_factory(self, rep: int): # -> GenFactoryBase
    """Create generators for training."""
    # Get data
    (x_train, y_train), (_x_test, _y_test) = mnist.load_data(self._num_train)

    # Hack data to just center 20x20, center of every 3th
    x_train = self._down_sample_images(x_train)
    _x_test = self._down_sample_images(_x_test)

    # Create
    gen_fact = data.generator.GenFactory(x_train, y_train, self._rec_type,
                                         train_ratio=self._train_ratio)

    # Randomize and save permutation
    gen_fact.randomize()
    _save_permutation(self._store_base, rep, self._name, gen_fact.records)

    self._assert_properties(gen_fact)
    return gen_fact

  def load_gen_factory(self, rep: int):
    """Create generator based on rep's permutation file."""
    # Get permutation
    perm = _load_permutation(self._store_base, rep)

    # Get data
    (x_train, y_train), (_x_test, _y_test) = mnist.load_data(self._num_train)

    # Hack data to just center 20x20, center of every 3th
    x_train = self._down_sample_images(x_train)
    _x_test = self._down_sample_images(_x_test)

    # Create generator
    gen_fact = data.generator.GenFactory(x_train, y_train, self._rec_type,
                                         train_ratio=self._train_ratio)
    gen_fact.randomize(np.array(perm))

    self._assert_properties(gen_fact)
    return gen_fact

class DatasetGtsrb(Dataset):
  """GTSRB that makes randomized generator factories."""
  _name = gtsrb.NAME
  _shape = gtsrb.SHAPE
  _num_labels = 10
  _rec_type = None

  def __init__(self, store_base: str,
               trim: int = None, ratio: float = None,
               save: bool = False,):
    """Set defaulted dataset properties. Store trim."""
    super().__init__()
    _ = store_base, save, trim, ratio
    #self._num_train = 60000 if not trim else trim  # fix
    #self._train_ratio = 0.9   # may change
#
#  def new_gen_factory(self, rep: int): # -> GenFactoryBase
#    """Create generators for training."""
#    # Create with dataset
#    #(x_train, y_train), (_x_test, _y_test) = load_data(self._num_train)
#    gen_fact = data.generator.GenFactoryGtsrb() # add args
#
#    # Randomize and save permutation
#    gen_fact.randomize()
#    perm_save_file = os.path.join(self.store_base_dir,
#                                  PERMUTE_FILE.format(rep=rep))
#    with open(perm_save_file, 'w') as perm_file:
#      gen_fact.save_ratio_perm(perm_file)
#
#    self._assert_properties(gen)
#    return gen_fact
#
#  def load_gen_factory(self, rep: int):
#    """Create generator based on permutation file."""
#    # Create with dataset
#    #(x_train, y_train), (_x_test, _y_test) = load_data(self._gnum_train)
#    gen_fact = data.generator.GenFactoryGtsrb() # add args
#
#    # Load permutation
#    perm_save_file = os.path.join(self.store_base_dir,
#                                  PERMUTE_FILE.format(rep=rep))
#    with open(perm_save_file, 'r') as perm_file:
#      gen_fact.load_ratio_perm(perm_file)
#
#    self._assert_properties(gen_fact)
#    return gen_fact
#



class DatasetMnistPred(Dataset):
  """MNIST predictions dataset that makes randomized generator factories."""

  def __init__(self, store_base: str,  # source of validation predictions
               save: bool = False, trim: int = None, ratio: float = None):
    """Set defaulted dataset properties. Store trim."""
    super().__init__(store_base)
    self._valid_base = "../../results/store_base"   # HACK
    self._attack_base = "../../results/attack_20180405_004134"   # HACK
    self._name = mnistpred.NAME  # should be class
    self._shape = mnistpred.SHAPE  # should be class
    self._num_labels = mnistpred.NUM_LABELS  # should be class
    self._rec_type = mnistpred.REC_TYPE  # should be class

    self._num_train = None # as need to find from input data

    self._train_ratio = 0.9 # HACK if not ratio else ratio
    if False:
      cfg = configparser.ConfigParser()
      cfg['Data'] = {'dataset': self._name,
                     'num train/valid': self._num_train,  # might fail
                     'ratio': str(self._train_ratio),}

      # this may need to change for prediction
      with open(os.path.join(store_base, DATA_DATASET_FILE), 'w') as configfile:
        cfg.write(configfile)

  @staticmethod
  def _transform(images: np.ndarray) -> np.ndarray:
    """Transform prediction grid into top n prediction and pad."""
    return 1

  def new_gen_factory(self, rep: int): # -> GenFactoryBase
    """Create generators for training."""
    # Get predictions from storebase for validation and attack
    valid_store = prediction.get_store(self._valid_base)
    attack_store = prediction.get_store(self._attack_base)
    # load the predictions for validation and attack images.
    valid_pred_grid = valid_store.get_pred(rep, prediction.Part.valid)
    valid_pred_grid = valid_pred_grid[0:224]
    attack_pred_grid = attack_store.get_pred(rep, prediction.Part.valid) 

    # concatenate data, transform that data
    combined_pred_grid = np.concatenate([valid_pred_grid, attack_pred_grid], axis=0)
    transformed_pred_grid = hinton_predict.execute_transform(combined_pred_grid)
    # concatenate that data and label
    valid_labels = np.zeros(shape=(len(valid_pred_grid)))
    attack_labels = np.ones(shape=(len(attack_pred_grid)))
    combined_labels = np.concatenate([valid_labels, attack_labels], axis=0)
    # Create
    gen_fact = data.generator.GenFactory(transformed_pred_grid, combined_labels, self._rec_type,
                                         train_ratio=self._train_ratio)

    #Randomize and save permutation
    # gen_fact.randomize()
    # with open(
    #   os.path.join(self._store_base,
    #                DATA_PERMUTE_FILE.format(rep=rep)), 'w') as perm_file:
    #   save_ratio_perm(perm_file, self._name, gen_fact.records.id)

    self._assert_properties(gen_fact)
    return gen_fact

  # No load factory at this time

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
