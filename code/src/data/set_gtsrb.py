## Copyright (C) 2017, Xinyu Liu <xinyuliu@berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
GTSRB as image, label, track. Image crop resize to 48x48 [-0.5, 0.5]. Label int.

Load_data returns (x_train, y_train, track_train), (x_test, y_test, track_test)
from the GTSRB training set, storing in local cache as needed.

Dataset constants.

GTSRB has 39,209 train 30/track; 12,639 test untracked.

Labels range: [0, 42]
Tracks range: low: 0, high: 6 - 74
Images: 30 per track

Train ratio should be < .83, to ensure at least one track in validation.

Original GTSRB pixel values in [0, 255], cast to [-0.5, 0.5].

Download, crop, resize if needed.
  Download training images and labels to ../data/GTSRB/Final_Training.
  Download test images with no labels to ../data/GTSRB/Final_Test. (not use yet)
  Preprocess crop and resize training to ../data/GTSRB/Processed_Final_Training

Load cropped data.

Train/validation track ids returned so that clients can split by tracks.

Current implementation returns train/validation in order by class, track, image.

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
MAX_TRAIN_RATIO = 0.86  # else will not have validation tracks for all classes

# Parameter associated with GTSRB dataset.
IM_SZ = 48  # image width and height
IM_C = 3  # image channels
INPUT_SHAPE = (IM_SZ, IM_SZ, IM_C)
NUM_LABELS = 43
NUM_TRAIN = 27930  # Based on GTSRB hard coded Train/Valid and Test split ratio
REC_TYPE = [
  ('id', 'u4'),
  ('trueLab', 'i4'),
  ('track', 'i4'),
  ('image', 'f4', SHAPE),
]

NEW_SIZE = 48 # Crop and resize all GTSRB images to 48x48.
TEST_RATIO = 0.3 # 70% traning set -> train/valid; 30% training set -> test.

# Download urls
_SITE = 'http://benchmark.ini.rub.de/Dataset/'
URL_TRAIN = _SITE + 'GTSRB_Final_Training_Images.zip'
URL_TEST = _SITE + 'GTSRB_Final_Test_Images.zip' # with GTSRB/ as top level
URL_TEST_ANN = _SITE + 'GTSRB_Final_Test_GT.zip' # with .csv as top level

# GTSRB data files go into areadefense/data/GTSRB
PATH_GTSRB_DIR = os.path.abspath(__file__ + '/../../../../data/GTSRB')
PATH_GTSRB_TRAIN_DIR = os.path.join(PATH_GTSRB_DIR, 'Final_Training/images/')
PATH_GTSRB_TEST_DIR = os.path.join(PATH_GTSRB_DIR, 'Final_Test/images/')
PATH_NEW_GTSRB_TRAIN_DIR = os.path.join(PATH_GTSRB_DIR,
                                        'Processed_Final_Training/images/')
PATH_ANN_FILE = os.path.join(PATH_GTSRB_DIR, '..', 'GT-final_test.csv')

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
    _download_file(URL_TEST_ANN, PATH_DATA_DIR)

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

def load_data(train_trim=None):
  """
  If not already stored locally, download GTSRB dataset.
  If not already done it, crop and resize images in GTSRB to 48x48,
    then store new dataset.

  Currently only reads returns the train/validation,  not the test.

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
  x_train, y_train, track_train = (
    read_processed_dataset(PATH_NEW_GTSRB_TRAIN_DIR))
  print('Reading datasets took {:.0f}s'.format(time.time()-start_time))

  # Later, Read test set, ...

  # Return after trim train/validate dataset if specified, thus losing classes.
  train_range = slice(None, train_trim)
  if DEBUG:
    print('set_gtsrb trim range:', train_range, flush=True)
  return ((make_float(x_train[train_range]), y_train[train_range],
          track_train[train_range]),
          (None, None, None,))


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
