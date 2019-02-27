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

import data.dataset
import data.dataset_fashion
import data.dataset_mnist
import data.dataset_mnist_tiny
import data.dataset_mnist_pred
import data.dataset_gtsrb

DEFAULT_DATASET = 'MNIST'
"""Default dataset to use."""

DATASET = {'MNIST': data.dataset_mnist.DatasetMnist,
           'MNIST_TINY': data.dataset_mnist_tiny.DatasetMnistTiny,
           'MNIST_PRED': data.dataset_mnist_pred.DatasetMnistPred,
           'FASHION': data.dataset_fashion.DatasetFashion,
           'GTSRB': data.dataset_gtsrb.DatasetGtsrb,}

def get_store(store_base: str,
              dataset_name: str = DEFAULT_DATASET,
              new: bool = True,#redundant with name, here, if we combine methods
              trim: int = None):
  """
  Return generator factory for dataset based on name. Save dataset info.

  Usage:
    dataset = data.get_store('MNIST', '../../results/my_experiment_today', trim)
  """
  return DATASET[dataset_name](store_base, trim=trim, new=new,)


def restore_store(store_base: str):#TODO merge w/ get_store with new = False arg
  """Reads config file, calls get_store() to restore dataset."""

  # Read config file
  cfg = configparser.ConfigParser()
  with open(os.path.join(store_base, data.dataset._DATASET_FILE)) as in_file:
    cfg.read_file(in_file)

  # Extract config data
  name = cfg['Data'].get('dataset')
  num_train = cfg['Data'].getint('num train/valid')

  # Use factory to return that dataset
  return get_store(store_base, name, new=False, trim=num_train,)




PX_MIN = -0.5  # pixel min value
PX_MAX = 0.5  # pixel max value

# BELOW is MNIST specific

# Data raw
PIXEL_DEPTH = 255  # pixel values BEFORE rescaled to [PX_MIN, PX_MAX]

# Data partitioning and use
PARTS = ['train', 'valid']
