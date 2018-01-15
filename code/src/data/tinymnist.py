## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Constants about TinyMNIST dataset.

 load_data() comes from mnist. Data is hacked down to size in generator.
"""

NAME = 'TINYMNIST'
SHAPE = (7, 7, 1)  # Smaller than MNIST to train fewer models
NUM_LABELS = 10
NUM_TRAIN = 60000
NUM_TEST = 10000
REC_TYPE = { # Same as MNIST
  'id': ('u4', 0),  # strings '    0' .. '59999', and '60000' .. '69999')
  'trueLab': ('u1', 1), # 0 .. 9 labels, could do string, but hot are sequential
  'image': (str(SHAPE) + 'f4', 2)  # [-0.5, 0.5] floats
}
