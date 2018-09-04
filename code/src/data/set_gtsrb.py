## Copyright (C) 2018, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Constants about GTSRB data"""

import os.path

NAME = 'GTSRB'
SHAPE = (48, 48, 3)

# Parameter associated with GTSRB dataset.
IM_SZ = 48  # image width and height
IM_C = 3  # image channels
INPUT_SHAPE = (IM_SZ, IM_SZ, IM_C)
NUM_LABELS = 43

# GTSRB data files go into areadefense/data/GTSRB
PATH_GTSRB_DIR = os.path.abspath(__file__ + '/../../../../data/GTSRB/')
PATH_GTSRB_TRAIN_DIR = os.path.abspath(
  __file__ + '/../../../../data/GTSRB/Final_Training/images/')
PATH_GTSRB_TEST_DIR = os.path.abspath(
  __file__ + '/../../../../data/GTSRB/Final_Test/images/')
PATH_NEW_GTSRB_TRAIN_DIR = os.path.abspath(
  __file__ + '/../../../../data/GTSRB/Processed_Final_Training/images/')


# Test code
if __name__ == '__main__':
  print('__file__', __file__)
  print('GTSRB_DIR', PATH_GTSRB_DIR)
  print('TRAIN_DIR', PATH_GTSRB_TRAIN_DIR)
  print('TEST_DIR', PATH_GTSRB_TEST_DIR)
