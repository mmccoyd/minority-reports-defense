## Copyright (C) 2017, Xinyu Liu <xinyuliu@berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
GTSRB as image, label, track. Image crop resize to 48x48 [-0.5, 0.5]. Label int.

Load_data returns (x_train, y_train, track_train), (x_test, y_test, track_test)
from the GTSRB training set, storing in local cache as needed.

Dataset constants.

Randomly split GTSRB 'Training' data into train/validate and test tracks,
 by, within each class, picking tracks to be in test.
TODO save the train test split for later reuse.

(GTSRB has 39,209 train, 12,639 test. Labels not available for test set).

Labels range: [0, 42]
Tracks range: low: 0, high: 6 - 74
Images: 30 per track

Original GTSRB pixel values in [0, 255], cast to [-0.5, 0.5].

Download, crop, resize if needed.
  Download training images and labels to ../data/GTSRB/Final_Training.
  Download test images with no labels to ../data/GTSRB/Final_Test. (we not use)
  Preprocess crop and resize training to ../data/GTSRB/Processed_Final_Training

Load cropped data.

Tracks returned so that clients can do train/validation splits by tracks.

Current implementation returns train and test in order by class, track, image.

Any trim extends from start of in-order train/validate set, losing classes.
"""

import os
import zipfile
import csv
import time
import urllib.request
import numpy as np

from PIL import Image

from mods_gtsrb.readTrafficSigns import read_processed_dataset

from config import PATH_DATA_DIR
from data.util import make_float

DEBUG = True

NAME = 'GTSRB'
SHAPE = (48, 48, 3)

# Parameter associated with GTSRB dataset.
IM_SZ = 48  # image width and height
IM_C = 3  # image channels
INPUT_SHAPE = (IM_SZ, IM_SZ, IM_C)
NUM_LABELS = 43
NUM_TRAIN = 27930  # Based on GTSRB hard coded Train/Valid and Test split ratio
REC_TYPE = [
  ('id', 'u4'),
  ('label', 'i4'),
  ('track', 'i4'),
  ('image', 'f4', SHAPE),
]

NEW_SIZE = 48 # Crop and resize all GTSRB images to 48x48.
TEST_RATIO = 0.3 # 70% traning set -> train/valid; 30% training set -> test.

# Download urls
_SITE = 'http://benchmark.ini.rub.de/Dataset/'
URL_TRAIN = _SITE + 'GTSRB_Final_Training_Images.zip'
URL_TEST = _SITE + 'GTSRB_Final_Test_Images.zip'

# GTSRB data files go into areadefense/data/GTSRB
PATH_GTSRB_DIR = os.path.abspath(__file__ + '/../../../../data/GTSRB')
PATH_GTSRB_TRAIN_DIR = os.path.join(PATH_GTSRB_DIR, 'Final_Training/images/')
PATH_GTSRB_TEST_DIR = os.path.join(PATH_GTSRB_DIR, 'Final_Test/images/')
PATH_NEW_GTSRB_TRAIN_DIR = os.path.join(PATH_GTSRB_DIR,
                                        'Processed_Final_Training/images/')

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
    print('GTSRB training set does not exist. downloading to', PATH_DATA_DIR)
    _download_file(URL_TRAIN, PATH_DATA_DIR)
  # Check if gtsrb_testing dir exists. If not, download.
  if not os.path.isdir(PATH_GTSRB_TEST_DIR):
    print('GTSRB testing set does not exist. downloading to', PATH_DATA_DIR)
    _download_file(URL_TEST, PATH_DATA_DIR)

  print('Download complete.')

def _preprocess(size=48):
  """
  Crop out image in bounding box, resize new image to (size, size), then save.
  """
  # Loop over all 43 classes.
  for cls in range(NUM_LABELS):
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

  print(__name__, 'Preprocess complete.', flush=True)

def _train_test_split(images, labels, tracks, test_ratio=0.3):
  """
  For each class, reserve test_ratio data as holdout test set based on tracks.

  I.e. data associated with some tracks appear only in train/valid,
       data associated with other tracks appear only in test.
  """
  # Allocate boolean array, initilize to all False.
  track_bool = np.zeros(tracks.shape, dtype=bool)

  for cls in range(NUM_LABELS):
    # Indexer of 1st track id in each class.
    if not cls:
      first_track_cls = 0
    else:
      first_track_cls += len(track_c)

    # Select all tracks from a class.
    track_c = tracks[labels == cls]

    # Randomize tracks.
    track_ids = np.unique(track_c)
    assert min(track_ids) == 0, track_ids
    perm = np.random.permutation(track_ids)
    num_tracks_test = int(track_ids.size * test_ratio) #num tracks only in test
    perm_train = perm[:-num_tracks_test]
    # first num_tracks_test tracks only appear in train/valid.
    # perm_test = perm[-num_tracks_test:] # rest of tracks only appear in test.

    # For each track id in perm_train, set boolean array to True.
    track_bool_c = np.isin(track_c, perm_train)
    track_bool[first_track_cls : first_track_cls + len(track_c)] = track_bool_c

    # Test track_bool_c matches perm_train.
    if DEBUG and cls == 0:
      print(__file__)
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

  print('set_gtsrb.py train/valid shapes {}, {}, {}'.format(
    x_train.shape, y_train.shape, track_train.shape))
  print('set_gtsrb.py test        shapes {}, {}, {}'.format(
    x_test.shape, y_test.shape, track_test.shape))

  return x_train, y_train, track_train, x_test, y_test, track_test

def load_data(train_trim=None):
  """
  If not already stored locally, download GTSRB dataset.
  If not arealy done it, crop and resize images in GTSRB to 48x48,
    then store new dataset.
  Split the GTSRB 'Train' into train/validate and test.

  Return:
    ((x_train, y_train, track_train), (x_test, y_test, track_test))
  """
  if DEBUG:
    print('set_gtsrb train_trim:', train_trim, flush=True)

  # Download gtsrb dataset.
  start_time = time.time()
  _download_dataset_if_not_exist()
  print('Downloading datasets took {:.0f}s'.format(time.time()-start_time))

  # Crop then resize images in gtsrb.
  start_time = time.time()
  if not os.path.isdir(PATH_NEW_GTSRB_TRAIN_DIR):
    _preprocess(NEW_SIZE)
  else:
    print('Training set already processed.')
  print('Preprocess datasets took {:.0f}s'.format(time.time()-start_time))

  # Read Training set, pre-processed images, labels
  start_time = time.time()
  x_train, y_train, tracks = read_processed_dataset(PATH_NEW_GTSRB_TRAIN_DIR)
  print('Reading datasets took {:.0f}s'.format(time.time()-start_time))

  # Split train set to train/valid and test.
  start_time = time.time()
  x_train, y_train, track_train, x_test, y_test, track_test = \
  _train_test_split(x_train, y_train, tracks, TEST_RATIO)
  print('Train/valid & test set split took {:.0f}s'.format(
    time.time()-start_time))

  # Return after trim train/validate dataset if specified, thus losing classes.
  train_range = slice(None, train_trim)
  if DEBUG:
    print('set_gtsrb trim range:', train_range, flush=True)
  return ((make_float(x_train[train_range]), y_train[train_range],
          track_train[train_range]),
          (make_float(x_test), y_test, track_test))


# Testing
def main():
  """Load the data and print shape and min, max."""
  print('__file__', __file__)
  print('GTSRB_DIR', PATH_GTSRB_DIR)
  print('TRAIN_DIR', PATH_GTSRB_TRAIN_DIR)
  print('TEST_DIR', PATH_GTSRB_TEST_DIR)

  x_train, _y_train, _track_train, _x_test, _y_test, _track_test = load_data()
  print('x_train shape', x_train.shape)
  print('pixel intensity range: [{}, {}].'.format(np.amin(x_train),
                                                  np.amax(x_train)))

if __name__ == '__main__':
  main()
