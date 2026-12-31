## Copyright (C) 2017, Xinyu Liu <xinyuliu@berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Test gtsrb.py: downloaded and resized GTSRB dataset; split train/valid and test
"""

import os
import time

import numpy as np
import matplotlib.pyplot as plt

# Reader from GTSRB sample code, not redistributed with the repo.
from mods_gtsrb.readTrafficSigns import read_dataset, read_processed_dataset

from config import RESULTS_BASE
import data.set_gtsrb as set_gtsrb
import data.util

DEBUG_DIR = os.path.join(RESULTS_BASE, 'debug_img')

def test_type_shap():
  """
  Test size and shape of processed GTSRB train set and print parameters.
  """
  # Get gtsrb data.
  (x_train, y_train, track_train), (_x_test, _y_test, _track_test) = (
    set_gtsrb.load_data())
  print('Test size and shape of processed GTSRB train set',
        '\nTest type',
        '\ntrain image: type {}, shape {}'.format(type(x_train), x_train.shape),
        '\ntrain label: type {}, shape {}'.format(type(y_train), y_train.shape),
        '\ntrain track: type {}, shape {}'.format(
          type(track_train), track_train.shape))

  test_id = 20
  print('label: {}, track: {}'.format(y_train[test_id], track_train[test_id]))
  #plt.imshow(x_train[test_id])
  #plt.show()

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
  (_x_train, y_train, track_train), (_x_test, y_test, track_test) = (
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


def print_set(lab, track):
  """Print tracks for each label."""
  print('labels size: {}, tracks size: {}'.format(lab.size, track.size))
  prev_lab, prev_track = 99, 99
  for id, (lab, track) in enumerate(zip(lab, track)):
    if prev_lab != lab:
      print()
      print('{:2d}: {:2d} '.format(lab, track), end='')
    elif prev_track != track:
      print('{:2d} '.format(track), end='')
    prev_lab, prev_track = lab, track
  print()

def test_train_test_split2():
  """
  List where tracks change.
  """
  # Get gtsrb data.
  (_x_train, y_train, track_train), (_x_test, y_test, track_test) = (
    set_gtsrb.load_data())
  print('\nTrain:')
  print_set(y_train, track_train)
  #print('\nTest:')
  #print_set(y_test, track_test)


def main1():
  """Load the data and print shape and min, max."""
  print('__file__', __file__)
  #print('GTSRB_DIR', PATH_GTSRB_DIR)
  #print('TRAIN_DIR', PATH_GTSRB_TRAIN_DIR)
  #print('TEST_DIR', PATH_GTSRB_TEST_DIR)

  (x_train, _y_train, _track_train), (_x_test, _y_test, _track_test) = (
    set_gtsrb.load_data())
  print('x_train shape', x_train.shape)
  print('pixel intensity range: [{}, {}].'.format(np.amin(x_train),
                                                  np.amax(x_train)))

  # Print an image's channels and save
  im_id = (0 * 30) + 29
  img0, lab0, trac0 = x_train[im_id], _y_train[im_id], _track_train[im_id],

  print('Image 0 shape: ', img0.shape, flush=True)
  print('Image 0 label: {}, track {}'.format(lab0, trac0))
  print('Image 0\n', data.util.img_to_str(img0, per_channel=True))

  os.makedirs(DEBUG_DIR, exist_ok=True)
  data.util.save_png_color(img0, os.path.join(DEBUG_DIR, 'img0'))


def main2():
  """Run above tests."""
  start_time = time.time()

  # Test type and shape.
  print('\n')
  #test_type_shap()

  # Test method preprocess.
  print('\n')
  #test_preprocess()

  # Test method train_test_split.
  print('\n')
  #test_train_test_split()

  # Print out when id and tracks change
  print('\n')
  test_train_test_split2()

  print('test code took {:.0f}s.'.format(time.time()-start_time))

if __name__ == '__main__':
  main1()
  #main2()
