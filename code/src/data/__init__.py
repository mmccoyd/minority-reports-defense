## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Factory to create datasets."""

# Make helper libraries available in the package.
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from collections import namedtuple
import configparser
from enum import Enum, unique
import os.path

import data.dataset_mnist
import data.dataset_mnist_tiny
import data.dataset_mnist_pred
#import data.dataset_gtsrb

DEFAULT_DATASET = 'MNIST'
"""Default dataset to use."""

class Part(object):
  """Detail partitions of the train and test data. Numbers may change."""
  train = 1
  valid = 2 # all the validation
  val1 = 3  # first half of validation
  val2 = 4  # second half of validation
  test = 30

def get_store(store_base: str,
              dataset_name: str = DEFAULT_DATASET,
              save: bool = True, trim: int = None, ratio: float = None):
  """
  Return generator factory for dataset based on name. Save dataset info.

  Usage:
    dataset = data.get_store('MNIST', '../../results/my_experiment_today', trim)
  """
  if dataset_name == 'MNIST':
    return data.dataset_mnist.DatasetMnist(store_base,
                                           trim=trim, ratio=ratio, save=save,)
  if dataset_name == 'MNIST_TINY':
    return data.dataset_mnist_tiny.DatasetMnistTiny(
      store_base, trim=trim, ratio=ratio, save=save,)
  if dataset_name == 'GTSRB':
    return data.dataset_gtsrb.DatasetGtsrb(store_base,
                                           trim=trim, ratio=ratio, save=save,)
  if dataset_name == 'MNIST_PRED':
    return data.dataset_mnist_pred.DatasetMnistPred(
      store_base, trim=trim, ratio=ratio, save=save,)

  raise ValueError('Invalid dataset name', dataset_name)

def restore_store(store_base: str):#TODO merge w/ get_store with new = False arg
  """Restore a dataset from store_base."""

  # Read config file
  cfg = configparser.ConfigParser()
  with open(os.path.join(store_base, _DATASET_FILE)) as in_file:
    cfg.read_file(in_file)

  # Extract config data
  name = cfg['Data'].get('dataset')
  num_train = cfg['Data'].getint('num train/valid')
  ratio = cfg['Data'].getfloat('ratio')

  # Use factory to return that dataset
  return get_store(store_base, name, save=False, trim=num_train, ratio=ratio)


PX_MIN = -0.5  # pixel min value
PX_MAX = 0.5  # pixel max value


# Parameter associated with GTSRB dataset.
G_IM_SZ = 48  # image width and height
G_IM_C = 3  # image channels
G_INPUT_SHAPE = (G_IM_SZ, G_IM_SZ, G_IM_C)
G_NUM_LABELS = 43


# BELOW is MNIST specific

# Data raw
PIXEL_DEPTH = 255  # pixel values BEFORE rescaled to [PX_MIN, PX_MAX]

# Data partitioning and use
PARTS = ['train', 'valid']

###
# Internal details
_DATASET_FILE = 'dataset.conf'
"""Dataset, trim, and train ratio."""

_PERMUTE_FILE = 'dataset{rep}'
"""Permutation indexes of data."""
