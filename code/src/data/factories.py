## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Return type of generator desired with data behind it.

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
from typing import Tuple
import numpy as np  # for type annotation

from data.mnist import load_data
import data.generator
import data.generatorgtsrb
import data.generatordir

class Factory(object):
  """Base class for randomized generator factories."""

  @property
  def shape(self) -> Tuple[int, int, int]:
    """Return shape of images. For setting up CNN."""
    return self._shape

  @property
  def num_labels(self) -> int:
    """Return number of labels used by images. For setting up CNN."""
    return self._num_labels

  @property
  def name(self) -> str:
    """Return name of dataset. For reporting."""
    return self._name

  @property
  def train_ratio(self) -> float:
    """Return what percent of train/valid is train. For reporting."""
    return self._train_ratio

  @property
  def num_train(self) -> int:
    """Number of images in train/validation after any trim. For reporting."""
    return self._num_train

  def _assert_properties(self, gen) -> None:
    """Check that factory and generator's data agree on dataset meta data."""
    assert gen.shape == self.shape, (gen.shape, self.shape)
    assert gen.num_labels == self.num_labels, (gen.num_labels, self.num_labels)
    assert gen.train_ratio == self.train_ratio, (
      gen.train_ratio, self.train_ratio)


class FactoryTinyMnist(Factory):
  """Factory that makes randomized tiny MNIST generator factories."""

  def __init__(self, trim: int = None):
    """Set defaulted dataset properties. Store trim."""
    self._shape = (7, 7, 1)
    self._num_labels = 10
    self._name = 'TINYMNIST'
    self._train_ratio = 0.9
    self._num_train = 60000 if not trim else trim

  @staticmethod
  def _down_sample_images(images: np.ndarray) -> np.ndarray:
    """Pick every few pixels from center area, returning smaller images."""
    return images[:, 4:24:3, 4:24:3]

  def new_gen_factory(self, perm_save_file: str): # -> GenFactoryBase
    """Create generators for training."""
    # Get data
    (x_train, y_train), (_x_test, _y_test) = load_data(self.num_train)

    # Hack data to just center 20x20, center of every 3th
    x_train = self._down_sample_images(x_train)
    _x_test = self._down_sample_images(_x_test)

    gen = data.generator.GenFactory(x_train, y_train)

    # Randomize and save permutation
    gen.randomize()
    with open(perm_save_file, 'w') as perm_file:
      gen.save_ratio_perm(perm_file)

    self._assert_properties(gen)
    return gen

  def load_gen_factory(self, perm_save_file: str):
    """Create generator based on permutation file."""
    # Get data
    (x_train, y_train), (_x_test, _y_test) = load_data(self.num_train)

    # Hack data to just center 20x20, center of every 3th
    x_train = self._down_sample_images(x_train)
    _x_test = self._down_sample_images(_x_test)

    # Create generator, load permutation
    gen = data.generator.GenFactory(x_train, y_train)
    with open(perm_save_file, 'r') as perm_file:
      gen.load_ratio_perm(perm_file)

    self._assert_properties(gen)
    return gen

  def load_gen_attacks(self, attacks_dir: str):
    """Create generator based on attack images."""
    return data.generatordir.GenFactoryDir(attacks_dir)


class FactoryMnist(Factory):
  """Factory that makes randomized MNIST generator factories."""

  def __init__(self, trim: int = None):
    """Set defaulted dataset properties. Store trim."""
    self._shape = (28, 28, 1)
    self._num_labels = 10
    self._name = 'MNIST'
    self._train_ratio = 0.9
    self._num_train = 60000 if not trim else trim

  def new_gen_factory(self, perm_save_file: str): # -> GenFactoryBase
    """Create generators for training."""
    # Create with dataset
    (x_train, y_train), (_x_test, _y_test) = load_data(self.num_train)
    gen_fact = data.generator.GenFactory(x_train, y_train)

    # Randomize and save permutation
    gen_fact.randomize()
    with open(perm_save_file, 'w') as perm_file:
      gen_fact.save_ratio_perm(perm_file)

    self._assert_properties(gen)
    return gen_fact

  def load_gen_factory(self, perm_save_file: str):
    """Create generator based on permutation file."""
    # Create with dataset
    (x_train, y_train), (_x_test, _y_test) = load_data(self.num_train)
    gen = data.generator.GenFactory(x_train, y_train)

    # Load permutation
    with open(perm_save_file, 'r') as perm_file:
      gen.load_ratio_perm(perm_file)

    self._assert_properties(gen)
    return gen

  def load_gen_attacks(self, attacks_dir: str):
    """Create generator based on attack images."""
    return data.generatordir.GenFactoryDir(attacks_dir)

class FactoryGtsrb(Factory):
  """Factory that makes randomized GTSRB generator factories."""

  def __init__(self, trim: int = None):
    """Set defaulted dataset properties. Store trim."""
    self._shape = (48, 48, 3)
    self._num_labels = 10
    self._name = 'GTSRB'
    self._train_ratio = 0.9   # may change
    self._num_train = 60000 if not trim else trim  # fix

  def new_gen_factory(self, perm_save_file: str): # -> GenFactoryBase
    """Create generators for training."""
    # Create with dataset
    #(x_train, y_train), (_x_test, _y_test) = load_data(self.num_train)
    gen_fact = data.generator.GenFactoryGtsrb() # add args

    # Randomize and save permutation
    gen_fact.randomize()
    with open(perm_save_file, 'w') as perm_file:
      gen_fact.save_ratio_perm(perm_file)

    self._assert_properties(gen)
    return gen_fact

  def load_gen_factory(self, perm_save_file: str):
    """Create generator based on permutation file."""
    # Create with dataset
    #(x_train, y_train), (_x_test, _y_test) = load_data(self.num_train)
    gen = data.generator.GenFactoryGtsrb() # add args

    # Load permutation
    with open(perm_save_file, 'r') as perm_file:
      gen.load_ratio_perm(perm_file)

    self._assert_properties(gen)
    return gen

  def load_gen_attacks(self, attacks_dir: str):
    """Create generator based on attack images."""
    return data.generatordir.GenFactoryDir(attacks_dir)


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
