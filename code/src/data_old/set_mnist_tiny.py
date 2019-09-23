## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Dataset Constants.

 load_data() comes from mnist. Data is hacked down to size in generator.
  TODO move load_data and size hacking here to mirror GTSRB.
"""

import numpy as np  # For np.ndarray

NAME = 'MNIST_TINY'
SHAPE = (7, 7, 1)  # Smaller than MNIST to train fewer models
NUM_LABELS = 10
NUM_TRAIN = 60000
NUM_TEST = 10000
REC_TYPE = [  # Same as MNIST
  ('id', 'u4'), # 'S5'),  # strings '    0' .. '59999', and '60000' .. '69999')
  ('trueLab', 'u1'),  # 0 .. 9 labels, could do string, but hots are sequential
  ('name', np.unicode_, 9), #c3_i69999 for class, id
  ('image', 'f4', SHAPE),  # [-0.5, 0.5] floats
]
