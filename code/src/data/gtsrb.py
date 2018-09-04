## Copyright (C) 2017, Xinyu Liu <xinyuliu@berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Get, preprocess (crop and resize), then provide access to GTSRB training set.
(GTSRB has 39,209 train, 12,639 test. Labels not available for test set).

Original GTSRB pixel values in [0, 255], cast to [-0.5, 0.5].
"""
# Add code dir to search path, so import custom packages works.
# https://stackoverflow.com/questions/17806673/
# where-shall-i-put-my-self-written-python-packages
import os
import sys
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__+'../../'))
sys.path.append(CURRENT_DIR)
# sys.path.append(
# '/Users/JasonLiu/research/security/area_defense/areadefense/code/')

import os
import zipfile
import csv
import time
import urllib.request
import numpy as np

from PIL import Image

from mods_gtsrb.readTrafficSigns import read_dataset, read_processed_dataset

from data import G_NUM_LABELS
from data.util import make_float
from config import URL_TRAIN, URL_TEST, \
                   PATH_DATA_DIR, PATH_GTSRB_TRAIN_DIR, \
                   PATH_GTSRB_TEST_DIR, PATH_NEW_GTSRB_TRAIN_DIR, \
                   NEW_SIZE, TEST_RATIO



def _download_file(url, path):
  """
  Download and upzip a zip file from url, then store it at path.
  Create directories in path, if not exist.
  """
  zip_filename, _ = urllib.request.urlretrieve(url)
  zip_file_obj = zipfile.ZipFile(zip_filename, 'r')
  zip_file_obj.extractall(path)
  # zipfile.ZipFile.extractall(zip_file_obj, path)

def _download_dataset_if_not_exist():
  """If not already stored locally, download GTSRB train and test sets."""
  # Check if gtsrb_training dir exists. If not, download.
  if not os.path.isdir(PATH_GTSRB_TRAIN_DIR):
    print('GTSRB training set does not exist. download.')
    _download_file(URL_TRAIN, PATH_DATA_DIR)
  # Check if gtsrb_testing dir exists. If not, download.
  if not os.path.isdir(PATH_GTSRB_TEST_DIR):
    print('GTSRB testing set does not exist. download.')
    _download_file(URL_TEST, PATH_DATA_DIR)

  print('Download complete.')

def _preprocess(size=48):
  """
  Crop out image in bounding box, resize new image to (size, size), then save.
  """
  # Loop over all 43 classes.
  for cls in range(G_NUM_LABELS):
    # If not already done it, create new dir to store cropped, resized images.
    new_prefix = PATH_NEW_GTSRB_TRAIN_DIR + '/' + format(cls, '05d') + '/'
    if not os.path.isdir(new_prefix):
      os.makedirs(new_prefix)
    # Create CSV reader for annotation file of original GTSRB images.
    prefix = PATH_GTSRB_TRAIN_DIR + '/' \
             + format(cls, '05d') + '/' # subdirectory for a specific class.
    metadata_file = prefix + 'GT-'+ format(cls, '05d') + '.csv'# annotation file
    gt_file = open(metadata_file)
    gt_reader = csv.reader(gt_file, delimiter=';') # parser for annotation file
    next(gt_reader) # skip header.
    # Loop over all images in current annotation file.
    for row in gt_reader:
      old_image = Image.open(prefix + row[0]) # 1th col: filename.
      bounding_box = (int(row[3]), int(row[4]), int(row[5]), int(row[6]))
      new_image = old_image.crop(bounding_box)#3rd-6th cols: bounding box coords
      new_image = new_image.resize((size, size))
      new_image.save(new_prefix + row[0]) # save crop, resize image at new dir.
    gt_file.close()

  print('Preprocess complete.')

def _train_test_split(images, labels, tracks, test_ratio=0.3):
  """
  For each class, reserve test_ratio data as holdout test set based on tracks.

  I.e. data associated with some tracks appear only in train/valid,
       data associated with other tracks appear only in test.
  """
  # Allocate boolean array, initilize to all False.
  track_bool = np.zeros(tracks.shape, dtype=bool)

  for cls in range(G_NUM_LABELS):
    # Indexer of 1st track id in each class.
    if not cls:
      first_track_cls = 0
    else:
      first_track_cls += len(track_c)

    # Select all images and tracks from a class.
    x_c = images[labels == cls]
    track_c = tracks[labels == cls]

    # Randomize tracks.
    num_tracks = np.unique(track_c)
    perm = np.random.permutation(num_tracks)
    num_tracks_test = int(num_tracks.size * test_ratio) #num tracks only in test
    perm_train = perm[:-num_tracks_test]
    # first num_tracks_test tracks only appear in train/valid.
    # perm_test = perm[-num_tracks_test:] # rest of tracks only appear in test.

    # For each track id in track_train, set boolean array to True.
    track_bool_c = np.isin(track_c, perm_train)
    track_bool[first_track_cls : first_track_cls + len(track_c)] = track_bool_c

    # Test track_bool_c matches perm_train.
    if cls == 0:
      print('track_c: {}'.format(track_c))
      print('perm_train: {}'.format(perm_train))
      print('track_bool_c: {}'.format(track_bool_c))

      # Count num of occurances of each track ids.
      unique, counts = np.unique(track_c, return_counts=True)
      trk_count_dic = dict(zip(unique, counts))
      print('class:{}, track: {}'.format(cls, trk_count_dic))

  # Split train/valid and test.
  x_train = images[track_bool]
  y_train = labels[track_bool]
  track_train = tracks[track_bool]

  x_test = images[np.invert(track_bool)]
  y_test = labels[np.invert(track_bool)]
  track_test = tracks[np.invert(track_bool)]

  print('train {}, {}, {}'.format(x_train.shape, y_train.shape,
                                  track_train.shape))
  print('test {}, {}, {}'.format(x_test.shape, y_test.shape, track_test.shape))

  return x_train, y_train, track_train, x_test, y_test, track_test

def _train_test_split_v1(images, labels, tracks, test_ratio=0.3):
  """
  For each class, reserve test_ratio data as holdout test set based on tracks,
  i.e. data associated with some tracks appear only in train/valid,
       data associated with other tracks appear only in test.
  """
  # Allocate boolean array, initilize to all False.
  track_bool = np.zeros(tracks.shape, dtype=bool)

  for cls in range(G_NUM_LABELS):
    # Indexer of 1st track id in each class.
    if not cls:
      first_track_cls = 0
    else:
      first_track_cls += len(track_c)

    # Select all images and tracks from a class.
    x_c = images[labels == cls]
    track_c = tracks[labels == cls]

    # Randomize tracks.
    num_tracks = np.max(track_c) + 1
    perm = np.random.permutation(num_tracks)
    num_tracks_test = int(num_tracks * test_ratio) # num tracks only in test.
    perm_train = perm[:-num_tracks_test]
    # first num_tracks_test tracks only appear in train/valid.
    perm_test = perm[-num_tracks_test:] # rest of tracks only appear in test.

    # For each track id in track_train, set boolean array to True.
    track_bool_c = np.isin(track_c, perm_train)
    track_bool[first_track_cls : first_track_cls + len(track_c)] = track_bool_c

  # Create a np record to store train/valid and test sets.
  # https://docs.scipy.org/doc/numpy-1.13.0/user/basics.rec.html
  # docs.scipy.org/doc/numpy-1.13.0/reference/generated/numpy.recarray.html
  rec_train_shape = (len(labels[track_bool]), 3) #
  rec_train_format = ['f8', 'i4', 'i4']
  rec_train_col = ['x', 'y', 'track']
  rec_train = np.recarray(rec_train_shape, rec_train_format, rec_train_col)

  rec_test_shape = (len(labels[track_bool]), 3) #
  rec_test_format = ['f8', 'i4', 'i4']
  rec_test_col = ['x', 'y', 'track']
  rec_test = np.recarray(rec_test_shape, rec_test_format, rec_test_col)

  # Split train/valid and test.
  rec_train.x = images[track_bool]
  rec_train.y = labels[track_bool]
  rec_train.track = tracks[track_bool]

  rec_test.x = images[np.invert(track_bool)]
  rec_test.y = labels[np.invert(track_bool)]
  rec_test.track = tracks[np.invert(track_bool)]

  print('train {}, {}, {}'.format(rec_train.x.shape, rec_train.y.shape,
                                  rec_train.track.shape))
  print('test {}, {}, {}'.format(rec_test.x.shape, rec_test.y.shape,
                                 rec_test.track.shape))

  return (rec.x_train, rec.y_train, rec.track_train,
          rec.x_test, rec.y_test, rec.track_test)

def load_data(train_trim=None):
  """
  If not already stored locally, download GTSRB dataset.
  If not arealy done it, crop and resize images in GTSRB to 48x48,
    then store new dataset.
  Return:
    ((x_train, y_train, track_train), (x_test, y_test, track_test))
  """
  # Download gtsrb dataset.
  start_time = time.time()
  _download_dataset_if_not_exist()
  print('Downloading datasets took {}s'.format(time.time()-start_time))

  # Crop then resize images in gtsrb.
  start_time = time.time()
  if not os.path.isdir(PATH_NEW_GTSRB_TRAIN_DIR):
    _preprocess(NEW_SIZE)
  else:
    print('Training set already processed.')
  print('Preprocess datasets took {}s'.format(time.time()-start_time))

  # Read pre-processed images, labels from train set.
  start_time = time.time()
  x_train, y_train, tracks = read_processed_dataset(PATH_NEW_GTSRB_TRAIN_DIR)
  print('Reading datasets took {}s'.format(time.time()-start_time))
  # print(x_train.shape, y_train.shape, track.shape)
  # plt.imshow(x_train[20])
  # plt.show()

  # Split train set to train/valid and test.
  start_time = time.time()
  x_train, y_train, track_train, x_test, y_test, track_test = \
  _train_test_split(x_train, y_train, tracks, TEST_RATIO)
  print('Train/valid & test set split took {}s'.format(time.time()-start_time))

  # Trim train dataset if specified.
  train_range = slice(None, train_trim)
  return (make_float(x_train[train_range]), y_train[train_range],
          track_train[train_range],
          make_float(x_test), y_test, track_test)

  # return (x_train[train_range], y_train[train_range],
  #         track_train[train_range],
  #         x_test, y_test, track_test)



def main():
  """Load the data as an exercise."""
  _x_train, _y_train, _track_train, _x_test, _y_test, _track_test = load_data()

  print(len(x_train.shape))
  print('pixel intensity ragne: [{}, {}].'.format(np.amin(x_train),
                                                  np.amax(x_train)))

# For testing purpose.
if __name__ == '__main__':
  main()


# File system:
# areadefense/
#   code/
#     data/
#       mnist.py: load_data()
#       generator.py: GenFactory
#       gtsrb.py: load_data()
#       gtsrb_generator.py
#       util.py: make_float, img_to_str, print_imgs_in_rows, save_png, read_png
#       test/
#         mnist.py
#         generator.py
#         gtsrb.py
#         gtsrb_generator.py
#         util.py
#
#     kerasmods/
#       mnist.py: load_data()
#
#     gtsrbmods/
#       readTrafficSigns.py: read_dataset(), read_processed_dataset
#
#     cnn.py
#     gtsrb_cnn.py
#
#   data/
#     GTSRB/
#       Final_Training/
#         images/...
#       Processed_Final_Training/
#         images/...
#       Final_Test/
#         images/...
