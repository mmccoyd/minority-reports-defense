## Copyright (C) 2017, Xinyu Liu <xinyuliu@berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Test gtsrb.py: downloaded and resized GTSRB dataset; split train/valid and test
"""
# Add code direcotry to path, so import data works.
import os
import sys
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__+'../../'))
sys.path.append(os.path.dirname(CURRENT_DIR))
# sys.path.append(
#   '/Users/JasonLiu/research/security/area_defense/areadefense/code/')

import os
import time
import numpy as np
import matplotlib.pyplot as plt
import data.gtsrb
# from data.util import img_to_str, print_imgs_in_rows
from data import G_NUM_LABELS
from config import PATH_GTSRB_TRAIN_DIR, PATH_NEW_GTSRB_TRAIN_DIR
from data.gtsrb import load_data
from gtsrbmods.readTrafficSigns import read_dataset, read_processed_dataset


def test_type_shap():
  """
  Test size and shape of processed GTSRB train set and print parameters.
  """
  # Get gtsrb data.
  x_train, y_train, track_train, x_test, y_test, track_test = load_data()
  print('Test size and shape of processed GTSRB train set',
        '\nTest type',
        '\ntype of train image: {}'.format(type(x_train)),
        '\ntype of train label: {}'.format(type(y_train)),
        '\ntype of train track: {}'.format(type(track_train)),
        '\nTest shape',
        '\nshape of train images: {}'.format(x_train.shape),
        '\nshape of train labels: {}'.format(y_train.shape),
        '\nshape of train tracks: {}'.format(track_train.shape))

  test_id = 20
  print('label: {}, track: {}'.format(y_train[test_id], track_train[test_id]))
  plt.imshow(x_train[test_id])
  plt.show()

def test_preprocess():
  """
  Test method preprocess.
  For each class, check origianl labels, track ids & processed labels,
  track ids match respectively,
  and display original and processed images.
  """
  x_train, y_train, track_train = read_dataset(PATH_GTSRB_TRAIN_DIR)
  x_ptrain, y_ptrain, track_ptrain = read_processed_dataset(
    PATH_NEW_GTSRB_TRAIN_DIR)

  for y, track, py, ptrack in zip(y_train, track_train, y_ptrain, track_ptrain):
    assert y == py, ('labels do not match. original: {}, processed: {}'.format(
      y, py))
    assert track == ptrack, (
      'track ids do not match. original: {}, processed: {}'.format(track,
                                                                   ptrack))

  # for img, pimg in zip(x_train, x_ptrain):
  #   f, (ax1, ax2) = plt.subplots(1, 2)
  #   ax1.imshow(img)
  #   ax2.imshow(pimg)
  #   plt.show()

def test_train_test_split():
  """
  Test method train_test_split.
  For each class, pick a track, check it exists in either train/valid or test,
  not both.
  """
  # Get gtsrb data.
  x_train, y_train, track_train, x_test, y_test, track_test = load_data()

  # Loop over all 43 classes.
  for cls in range(G_NUM_LABELS):
    # track ids only in train.
    unique_track_train = np.unique(track_train[y_train == cls])
    # track ids only in test.
    unique_track_test = np.unique(track_test[y_test == cls])
    # all track ids in a class.
    track_id = np.concatenate((unique_track_train, unique_track_test))

    # Check neither unique_track_train nor unique_track_test is empty.
    assert len(unique_track_train), 'unique_track_train is empty.'
    assert len(unique_track_test), 'unique_track_test is emptys.'

    # Check unique_track_train and unique_track_test not intersected.
    intersection = np.intersect1d(unique_track_train, unique_track_test)
    assert not len(intersection), \
               'track id both train/valid & test. \
               \ntracks in train: {}\n tracks in test: {}\n intersection: {}.' \
                .format(unique_track_train, unique_track_test, intersection)

if __name__ == '__main__':
  start_time = time.time()

  # Test type and shape.
  test_type_shap()
  # Test method preprocess.
  test_preprocess()
  # Test method train_test_split.
  test_train_test_split()

  print('test code took {}s.'.format(time.time()-start_time))
