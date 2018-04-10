## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Factory to create datasets. See package readme."""

# Make helper libraries available in the package.
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from collections import namedtuple
import configparser
from enum import Enum, unique
import os.path

from config import DATA_DATASET_FILE
import data.dataset  # For Dataset[foo]

DEFAULT_DATASET = 'MNIST'
"""Default dataset to use."""

#@unique
class Part(object):
  """Detail partitions of the train and test data. Numbers may change."""
  train = 1
  valid = 2 # all the validation
  val1 = 3  # first half of validation
  val2 = 4  # second half of validation
  test = 30


def factory(store_base: str,
            dataset_name: str = DEFAULT_DATASET,
            save: bool = True, trim: int = None, ratio: float = None):
  """
  Return generator factory for dataset based on name. Save dataset info.

  Usage:
    dataset = data.factory('MNIST', '.', trim)
  """
  if dataset_name == 'TINYMNIST':
    return data.dataset.DatasetTinyMnist(store_base, save=save,
                                         trim=trim, ratio=ratio)
  if dataset_name == 'MNIST':
    return data.dataset.DatasetMnist(store_base, save=save,
                                     trim=trim, ratio=ratio)
  if dataset_name == 'GTSRB':
    return data.dataset.DatasetGtsrb(store_base, save=save,
                                     trim=trim, ratio=ratio)
  raise ValueError('Invalid dataset name', dataset_name)

def restore(store_base: str):
  """Restore a dataset from savebase."""

  # Read config file
  cfg = configparser.ConfigParser()
  with open(os.path.join(store_base, DATA_DATASET_FILE)) as in_file:
    cfg.read_file(in_file)

  # Extract
  name = cfg['Data'].get('dataset')
  num_train = cfg['Data'].getint('num train/valid')
  ratio = cfg['Data'].getfloat('ratio')

  # Use factory to return
  return factory(store_base, name, save=False, trim=num_train, ratio=ratio)


PX_MIN = -0.5  # pixel min value
PX_MAX = 0.5  # pixel max value

# BELOW is MNIST specific

# Data raw
PIXEL_DEPTH = 255  # pixel values BEFORE rescaled to [PX_MIN, PX_MAX]

# Data partitioning and use
PARTS = ['train', 'valid']
