## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Constants about prediction grids dataset.

 load_data() is done by main....
"""

NAME = 'MNISTPRED'
SHAPE = (25, 25, 5)  # 21 x 21 MNIST pred grid  + 2 padding on all sides
NUM_LABELS = 2
# NUM_TRAIN = 60000
# NUM_TEST = 10000
REC_TYPE = [  # Same as MNIST
  ('id', 'u4'), # 'S5'),  # strings '    0' .. '59999', and '60000' .. '69999')
  ('trueLab', 'u1'),  # 0 .. 9 labels, could do string, but hots are sequential
  ('image', 'f4', SHAPE),  # [0, 1] floats
]
