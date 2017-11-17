## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""All details about the data."""

# Make helper libraries available in the package.
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from collections import namedtuple

# Data as we use it
PX_MIN = -0.5  # pixel min value
PX_MAX = 0.5  # pixel max value
IM_SZ = 28  # image width and height
IM_C = 1  # image channels
INPUT_SHAPE = (IM_SZ, IM_SZ, IM_C)
NORMALIZATION_AXIS = 3   # The Channel axis, for batch normalization

# Data raw
PIXEL_DEPTH = 255  # pixel values BEFORE rescaled to [PX_MIN, PX_MAX]

# Data partitioning and use
PARTS = ['train', 'valid']

NUM_LABELS = 10
