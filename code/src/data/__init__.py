## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Factory to create datasets. Details about the (MNIST) data. """

# Make helper libraries available in the package.
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from collections import namedtuple

import data.factories

def factory(dataset: str, trim: int = None):
  """
  Return generator factory for dataset based on name.

  Usage:
    dataset = data.factory('MNIST', trim)
  """
  if dataset == 'TINYMNIST':
    return data.factories.FactoryTinyMnist(trim)

  if dataset == 'MNIST':
    return data.factories.FactoryMnist(trim)

  if dataset == 'GTSRB':
    return data.factories.FactoryGtsrb(trim)

  raise ValueError('Invalid dataset name', dataset)


PX_MIN = -0.5  # pixel min value
PX_MAX = 0.5  # pixel max value

# BELOW is MNIST specific

# Data as we use it
IM_SZ = 28  # image width and height
IM_C = 1  # image channels
INPUT_SHAPE = (IM_SZ, IM_SZ, IM_C)

# Data raw
PIXEL_DEPTH = 255  # pixel values BEFORE rescaled to [PX_MIN, PX_MAX]

# Data partitioning and use
PARTS = ['train', 'valid']

NUM_LABELS = 10
