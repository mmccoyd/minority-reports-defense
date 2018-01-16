## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Classes for access to dataset information and randomized generator creation.

Usage:
  dataset = factory.make('MNIST', trim)

  CNN setup:
    (_, _, channels) = dataset.shape
    num_labels       = dataset.num_labels

  Reporting:
    name             = dataset.name
    ratio            = dataset.train_ratio
    num_train_val    = dataset.num_train

  Training:
    gen_fact = dataset.newGenFactory(perm_save_file = '..foo')
      -> loads data, randomizes, saves permutation
    train(gen_fact.train(), gen_fact.train_batches)

  Validation/Testing:
    gen_fact = dataset.loadGenFactory(perm_save_file = '..foo')
    validate(gen_fact.valid(), gen_fact.valid_batches)
    test(gen_fact.test(), gen_fact.test_batches)

"""
# TODO move parts of above description to module __init__

from abc import ABC, abstractmethod
import configparser
import json
import os.path
from typing import Tuple, List
import numpy as np  # for type annotation

from config import DATA_DATASET_FILE, DATA_PERMUTE_FILE


# MNIST
import data.mnist as mnist
import data.generator  # also for tinymnist
import data.generatordir  # also for tinymnist

# TinyMNIST
import data.tinymnist as tinymnist

# GTSRB
import data.gtsrb as gtsrb
import data.generatorgtsrb

class Dataset(object):
  """Base class for data access, creates randomized generator factories."""

  def __init__(self, store_base):
    """Set properties to None."""
    self._name = None  # should be class
    self._shape = None  # should be class
    self._num_labels = None  # should be class
    self._rec_type = None  # should be class
    self._num_train = None
    self._train_ratio = None
    self._store_base = store_base

  @property
  def name(self) -> str:
    """Return name of dataset. For reporting."""
    return self._name

  @property
  def shape(self) -> Tuple[int, int, int]:
    """Return shape of images. For setting up CNN."""
    return self._shape

  @property
  def num_labels(self) -> int:
    """Return number of labels used by images. For setting up CNN."""
    return self._num_labels

  @property
  def rec_type(self) -> List:
    """Return list of numpy types of data columns: id, label, image"""
    return self._rec_type

  @property
  def num_train(self) -> int:
    """Number of images in train/validation after any trim. For reporting."""
    return self._num_train

  @property
  def train_ratio(self) -> float:
    """Return what percent of train/valid is train. For reporting."""
    return self._train_ratio

  @property
  def store_base(self) -> str:
    """Store root of where we keep permutation files from generators."""
    return self._store_base

  def _assert_properties(self, gen) -> None:
    """Check that factory and generator's data agree on dataset meta data."""
    assert gen.shape == self.shape, (gen.shape, self.shape)
    assert gen.num_labels == self.num_labels, (gen.num_labels, self.num_labels)
    assert gen.train_ratio == self.train_ratio, (
      gen.train_ratio, self.train_ratio)


class DatasetTinyMnist(Dataset):
  """Tiny MNIST dataset that makes randomized generator factories."""

  def __init__(self, store_base: str,
               save: bool = False, trim: int = None, ratio: float = None):
    """Set defaulted dataset properties. Store trim."""
    super().__init__(store_base)
    self._name = tinymnist.NAME  # should be class
    self._shape = tinymnist.SHAPE  # should be class
    self._num_labels = tinymnist.NUM_LABELS  # should be class
    self._rec_type = tinymnist.REC_TYPE  # should be class
    self._num_train = tinymnist.NUM_TRAIN if not trim else trim
    self._train_ratio = 0.9 if not ratio else ratio
    if save:
      cfg = configparser.ConfigParser()
      cfg['Data'] = {'dataset': self._name,
                     'num train/valid': self._num_train,
                     'ratio': str(self._train_ratio),}
      with open(os.path.join(store_base, DATA_DATASET_FILE), 'w') as configfile:
        cfg.write(configfile)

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
    with open(
      os.path.join(self._store_base,
                   DATA_PERMUTE_FILE.format(rep=rep)), 'w') as perm_file:
      save_ratio_perm(perm_file, self._name, gen_fact.records.id)

    self._assert_properties(gen_fact)
    return gen_fact

  def load_gen_factory(self, rep: int):
    """Create generator based on rep's permutation file."""
    # Get permutation
    with open(
      os.path.join(self._store_base,
                   DATA_PERMUTE_FILE.format(rep=rep)), 'r') as perm_file:
      perm = load_ratio_perm(perm_file)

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

  def load_gen_attacks(self, rep: int):
    """Create generator based on attack images."""
    return data.generatordir.GenFactoryDir(
      os.path.join(self._store_base, str(rep))) # TODO This is wrong


class DatasetMnist(Dataset):
  """MNIST Dataset that makes randomized generator factories."""

  def __init__(self, store_base: str,
               save: bool = False, trim: int = None, ratio: float = None):
    """Set defaulted dataset properties. Store trim."""
    super().__init__(store_base)
    self._name = mnist.NAME
    self._shape = mnist.SHAPE
    self._num_labels = mnist.NUM_LABELS
    self._rec_type = mnist.REC_TYPE
    self._num_train = mnist.NUM_TRAIN if not trim else trim
    self._train_ratio = 0.9 if not ratio else ratio
    if save:
      cfg = configparser.ConfigParser()
      cfg['Data'] = {'dataset': self._name,
                     'num train/valid': self._num_train,
                     'ratio': str(self._train_ratio),}
      with open(os.path.join(store_base, DATA_DATASET_FILE), 'w') as configfile:
        cfg.write(configfile)

  def new_gen_factory(self, rep: int): # -> GenFactoryBase
    """Create generators for training."""
    # Create with dataset
    (x_train, y_train), (_x_test, _y_test) = mnist.load_data(self._num_train)
    gen_fact = data.generator.GenFactory(x_train, y_train, self._rec_type)

    # Randomize and save permutation
    gen_fact.randomize()
    with open(
      os.path.join(self._store_base,
                   DATA_PERMUTE_FILE.format(rep=rep)), 'w') as perm_file:
      save_ratio_perm(perm_file, self._name, gen_fact.records.id)

    self._assert_properties(gen_fact)
    return gen_fact

  def load_gen_factory(self, rep: int):
    """Create generator based on rep's permutation file."""
    # Get permutation
    with open(
      os.path.join(self._store_base,
                   DATA_PERMUTE_FILE.format(rep=rep)), 'r') as perm_file:
      perm = load_ratio_perm(perm_file)

    # Create with dataset and permutation
    (x_train, y_train), (_x_test, _y_test) = mnist.load_data(self._num_train)
    gen_fact = data.generator.GenFactory(x_train, y_train, self._rec_type,
                                         train_ratio=self._train_ratio)
    gen_fact.randomize(np.array(perm))

    self._assert_properties(gen_fact)
    return gen_fact

  def load_gen_attacks(self, rep: int):
    """Create generator based on attack images."""
    return data.generatordir.GenFactoryDir(
      os.path.join(self._store_base, str(rep))) # TODO This is wrong

def save_ratio_perm(out_file, name: str, perm: np.ndarray) -> None:
  """Save ratio and permutation to file."""
  out_file.write("Dataset name followed by "
                 "all image indices, train and validation.\n")
  out_file.write('Dataset: ' + name + '\n')
  out_file.write(json.dumps(perm.tolist()))

def load_ratio_perm(in_file) -> Tuple:
  """Read and return ratio and permutation from file."""
  _ = in_file.readline() # Ignore the comment line
  _ = in_file.readline() # Ignore the name line
  perm = np.asarray(json.loads(in_file.readline()))
  return perm


class DatasetGtsrb(Dataset):
  """GTSRB that makes randomized generator factories."""
  def __init__(self, store_base: str, save: bool = False,
               trim: int = None, ratio: float = None):
    """Set defaulted dataset properties. Store trim."""
    super().__init__()
    _ = store_base, save, trim, ratio
    self._name = gtsrb.NAME
    self._shape = gtsrb.SHAPE
    #self._num_labels = 10
    #self._rec_type = None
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
  #def load_gen_attacks(self, rep: int):
  #  """Create generator based on attack images."""
  #  return data.generatordir.GenFactoryDir(
  #    os.path.join(self.store_base_dir, str(rep))) # TODO This is wrong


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
