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

from data.mnist import load_data
import data.generator


class FactoryTinyMnist(object):
  """Factory, for tiny play MNIST images, that makes generator factories."""

  def __init__(self, trim: int = None):
    """Store trim."""
    self.trim = trim

  @property
  def shape(self) -> Tuple[int, int, int]:
    """Return shape of images. For setting up CNN."""
    return (7, 7, 1)

  @property
  def num_labels(self) -> int:
    """Return number of labels used by images. For setting up CNN."""
    return 10

  @property
  def train_ratio(self) -> float:
    """Return what percent of train/valid is train. For reporting."""
    return 0.9

  @property
  def num_train(self) -> int:
    """Number of images in train/validation after any trim. For reporting."""
    return 60000 if not self.trim else self.trim

  def new_gen_factory(self, perm_save_file: str): # -> GenFactoryBase
    """Create generators for training."""
    # Create with dataset
    (x_train, y_train), (_x_test, _y_test) = load_data(self.trim)

    # Just center 20x20, center of every 3th
    x_train = x_train[:, 4:24:3, 4:24:3]
    _x_test = _x_test[:, 4:24:3, 4:24:3]
    gen = data.generator.GenFactory(x_train, y_train)

    # Randomize and save permutation
    gen.randomize()
    with open(perm_save_file, 'w') as perm_file:
      gen.save_ratio_perm(perm_file)

    # Check that factory and reality agree on dataset meta data
    assert gen.shape == self.shape, (gen.shape, self.shape)
    assert gen.num_labels == self.num_labels, (gen.num_labels, self.num_labels)
    assert gen.train_ratio == self.train_ratio, (
      gen.train_ratio, self.train_ratio)

    return gen

class FactoryMnist(object):
  """A factory that makes generator factories."""

  def __init__(self, trim: int = None):
    """Store trim."""
    self.trim = trim

  @property
  def shape(self) -> Tuple[int, int, int]:
    """Return shape of images. For setting up CNN."""
    return (28, 28, 1)

  @property
  def num_labels(self) -> int:
    """Return number of labels used by images. For setting up CNN."""
    return 10

  @property
  def train_ratio(self) -> float:
    """Return what percent of train/valid is train. For reporting."""
    return 0.9

  @property
  def num_train(self) -> int:
    """Number of images in train/validation after any trim. For reporting."""
    return 60000 if not self.trim else self.trim

  def new_gen_factory(self, perm_save_file: str): # -> GenFactoryBase
    """Create generators for training."""
    # Create with dataset
    (x_train, y_train), (_x_test, _y_test) = load_data(self.trim)
    gen_fact = data.generator.GenFactory(x_train, y_train)

    # Randomize and save permutation
    gen_fact.randomize()
    with open(perm_save_file, 'w') as perm_file:
      gen_fact.save_ratio_perm(perm_file)

    # Check that factory and reality agree on dataset meta data
    assert gen_fact.shape == self.shape
    assert gen_fact.num_labels == self.num_labels
    assert gen_fact.train_ratio == self.train_ratio

    return gen_fact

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
