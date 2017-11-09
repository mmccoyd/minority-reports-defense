## Copyright (C) 2017, Xinyu Liu <xinyuliu@berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Test gtsrb.py: downloaded and resized GTSRB dataset; split train/valid and test
"""
# Add code direcotry to path, so import data works.
import os
import sys
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__+'../../'))
sys.path.append(os.path.dirname(CURRENT_DIR))
# sys.path.append('/Users/JasonLiu/research/security/area_defense/areadefense/code/')

import time
# import numpy as np
import data.gtsrb
# from data.util import img_to_str, print_imgs_in_rows

def test_code():
  """
  Test load_data in gtsrb.py and print parameters.
  """
  (x_train, y_train, tracks_train), (x_test, y_test, tracks_test) = \
  data.gtsrb.load_data()

  print('Test gtsrb.load_data: load resized GTSRB train and test sets',
        '\nTest type',
        '\ntype of train image: {}'.format(type(x_train)),
        '\ntype of train label: {}'.format(type(y_train)),
        '\ntype of train track: {}'.format(type(tracks_train)),
        '\ntype of test image: {}'.format(type(x_test)),
        '\ntype of test label: {}'.format(type(y_test)),
        '\ntype of test track: {}'.format(type(tracks_test)),
        '\nTest shape',
        '\ntrain images shape: {}'.format(x_train.shape),
        '\ntrain labels shape: {}'.format(y_train.shape),
        '\ntrain tracks shape: {}'.format(tracks_train.shape),
        '\ntest images shape: {}'.format(x_test.shape),
        '\ntest labels shape: {}'.format(y_test.shape),
        '\ntracks labels shape: {}'.format(tracks_test.shape))

if __name__ == '__main__':
  START_TIME = time.time()
  test_code()
  print('test code took {}s.'.format(time.time()-START_TIME))
