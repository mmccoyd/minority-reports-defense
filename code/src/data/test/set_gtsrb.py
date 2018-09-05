## Copyright (C) 2017, Xinyu Liu <xinyuliu@berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Test gtsrb.py: downloaded and resized GTSRB dataset; split train/valid and test
"""

import time

import numpy as np
import matplotlib.pyplot as plt

from mods_gtsrb.readTrafficSigns import read_dataset, read_processed_dataset

import data.set_gtsrb as set_gtsrb

def test_type_shap():
  """
  Test size and shape of processed GTSRB train set and print parameters.
  """
  # Get gtsrb data.
  x_train, y_train, track_train, _x_test, _y_test, _track_test = (
    set_gtsrb.load_data())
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
  For each class, check original labels, track ids & processed labels,
  track ids match respectively,
  and display original and processed images.
  """
  _x_train, y_train, track_train = read_dataset(set_gtsrb.PATH_GTSRB_TRAIN_DIR)
  _x_ptrain, y_ptrain, track_ptrain = read_processed_dataset(
    set_gtsrb.PATH_NEW_GTSRB_TRAIN_DIR)

  for lab, track, p_lab, ptrack in zip(
      y_train, track_train, y_ptrain, track_ptrain):
    assert lab == p_lab, (
      'labels do not match. original: {}, processed: {}'.format(
      lab, p_lab))
    assert track == ptrack, (
      'track ids do not match. original: {}, processed: {}'.format(track,
                                                                   ptrack))

def test_train_test_split():
  """
  Test method train_test_split.
  For each class, pick a track, check it exists in either train/valid or test,
  not both.
  """
  # Get gtsrb data.
  _x_train, y_train, track_train, _x_test, y_test, track_test = (
    set_gtsrb.load_data())

  # Loop over all 43 classes.
  for cls in range(set_gtsrb.NUM_LABELS):
    # track ids only in train.
    unique_track_train = np.unique(track_train[y_train == cls])
    # track ids only in test.
    unique_track_test = np.unique(track_test[y_test == cls])
    # all track ids in a class.
    _track_id = np.concatenate((unique_track_train, unique_track_test))

    # Check neither unique_track_train nor unique_track_test is empty.
    assert unique_track_train.size, 'unique_track_train is empty.'
    assert unique_track_test.size, 'unique_track_test is emptys.'

    # Check unique_track_train and unique_track_test not intersected.
    intersection = np.intersect1d(unique_track_train, unique_track_test)
    assert not intersection.size, \
               'track id both train/valid & test. \
               \ntracks in train: {}\n tracks in test: {}\n intersection: {}.' \
                .format(unique_track_train, unique_track_test, intersection)

def main():
  """Run above tests."""
  start_time = time.time()

  # Test type and shape.
  test_type_shap()
  # Test method preprocess.
  test_preprocess()
  # Test method train_test_split.
  test_train_test_split()

  print('test code took {:.0f}s.'.format(time.time()-start_time))

if __name__ == '__main__':
  main()
