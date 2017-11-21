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
# sys.path.append('/Users/JasonLiu/research/security/area_defense/areadefense/code/')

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
  (x_train, y_train, track_train), (x_test, y_test, track_test) = load_data()
  print('Test size and shape of processed GTSRB train set',
        '\nTest type',
        '\ntype of train image: {}'.format(type(x_train)),
        '\ntype of train label: {}'.format(type(y_train)),
        '\ntype of train track: {}'.format(type(track_train)),
        '\nTest shape',
        '\ntrain images shape: {}'.format(x_train.shape),
        '\ntrain labels shape: {}'.format(y_train.shape),
        '\ntrain tracks shape: {}'.format(track_train.shape))

def test_preprocess():
  """
  Test method preprocess. 
  For each class, check origianl labels, track ids & processed labels, track ids match respectively,
  and display original and processed images.
  """
  x_train, y_train, track_train = read_dataset(PATH_GTSRB_TRAIN_DIR)
  x_ptrain, y_ptrain, track_ptrain = read_processed_dataset(PATH_NEW_GTSRB_TRAIN_DIR)

  for y, track, py, ptrack in zip(y_train, track_train, y_ptrain, track_ptrain):
    assert y == py, 'labels do not match. original: {}, processed: {}'.format(y, py)
    assert y == py, 'track ids do not match. original: {}, processed: {}'.format(track, ptrack)

  # for img, pimg in zip(x_train, x_ptrain):
  #   f, (ax1, ax2) = plt.subplots(1, 2)
  #   ax1.imshow(img)
  #   ax2.imshow(pimg)
  #   plt.show()

def test_train_test_split():
  """
  Test method train_test_split. 
  For each class, pick a track, check it exists in either train/valid or test, not both.
  """
  # Get gtsrb data.
  (x_train, y_train, track_train), (x_test, y_test, track_test) = load_data()

  print(x_train.shape, y_train.shape, track_train.shape)

  # Loop over all 43 classes.
  for cls in range(G_NUM_LABELS):
    unique_track_train = np.unique(track_train[y_train == cls]) # track ids only in train.
    unique_track_test = np.unique(track_test[y_test == cls]) # track ids only in test.
    track_id = np.concatenate((unique_track_train, unique_track_test)) # all track ids in a class.

    rand_track = np.random.randint(0, len(track_id)) # pick a random track id.

    is_rand_track_in_train = rand_track in unique_track_train and \
                             rand_track not in unique_track_test
    is_rand_track_in_test = rand_track not in unique_track_train and \
                            rand_track in unique_track_test
    assert (is_rand_track_in_train or is_rand_track_in_test), \
           'rand_track: {} \nunique_track_train: {}\n unique_track_test: {}'\
           .format(rand_track, unique_track_train, unique_track_test)

if __name__ == '__main__':
  start_time = time.time()

  # Test type and shape.
  test_type_shap()
  # Test method preprocess.
  test_preprocess()
  # Test method train_test_split.
  test_train_test_split()

  print('test code took {}s.'.format(time.time()-start_time))
