## gtsrb.py -- GTSRB images/labels, maybe train trimmed to initial images
##
## Copyright (C) 2017, Xinyu Liu <xinyuliu@berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Get, preprocess (crop and resize), then provide access to GTSRB dataset.


Returns pixels in range [TODO, TODO]   want [-0.5, 0.5]
"""
import os
import zipfile
import shutil
import csv
import time
import urllib.request
import numpy as np
import matplotlib.pyplot as plt

from data.util import make_float
from PIL import Image

NUM_CLASSES = 43 # GTSRB has 43 classes, labelled 0 - 42.
NEW_SIZE = 48 # Crop and resize all GTSRB images to 48x48.
TEST_RATIO = 0.3 # 70% traning set -> train/valid; 30% training set -> test.

def download_file(url, path):
  """
  Download and upzip a zip file from url, then store it at path.
  """
  zip_filename, _ = urllib.request.urlretrieve(url)
  zip_file_obj = zipfile.ZipFile(zip_filename, 'r')
  zipfile.ZipFile.extractall(zip_file_obj, path)

def dowload_dataset(url):
  """
  If not already stored locally, download GTSRB dataset.
  """
  url_train = url[0]
  url_test = url[1]
  # Creat paths.
  path_data_dir = os.path.abspath(__file__ + '/../../../data/')
  path_gtsrb_dir = os.path.abspath(__file__ + '/../../../data/GTSRB')
  path_gtsrb_train_dir = os.path.abspath(
    __file__ + '/../../../data/GTSRB/Final_Training/images')
  path_gtsrb_test_dir = os.path.abspath(
    __file__ + '/../../../data/GTSRB/Final_Test/images')

  # First check if there is a data directory that stores datasets.
  if not os.path.isdir(path_data_dir):
    print('Data dir does not exist.')

  # Check gtsrb_training and gtsrb_testing dir exist. If not, download.
  if not os.path.isdir(path_gtsrb_dir):
    print('GTSRB dir does not exist. Download training and testing sets.')
    # download both train and test.
    download_file(url_train, path_data_dir)
    download_file(url_test, path_data_dir)
  elif not os.path.isdir(path_gtsrb_train_dir):
    print('GTSRB dir exists. Training set do not exist. download.')
    # download train.
    download_file(url_train, path_data_dir)
  elif not os.path.isdir(path_gtsrb_test_dir):
    print('GTSRB dir exists. Testing set do not exist. download.')
    # download test.
    download_file(url_test, path_data_dir)
  else:
    print('GTSRB dir exists. Training and testing sets exist.')

  return path_gtsrb_train_dir, path_gtsrb_test_dir

def read_dataset(path_dir):
  """
  Read GTSRB training set, which contains 39,209 train samples.

  Arguments: path to GTSRB training set, for example './GTSRB/Training/images'
  Returns:   list of images, list of corresponding labels
  Modified code from http://benchmark.ini.rub.de/Dataset/GTSRB_Python_code.zip.
  """
  images = [] # images.
  labels = [] # corresponding labels.
  tracks = [] # track numbers, represent which video the image was from.
  # loop over all 43 classes.
  for cls in range(NUM_CLASSES):
    prefix = path_dir + '/' + format(cls, '05d') + '/' # subdir for a class.
    gtFile = open(prefix + 'GT-'+ format(cls, '05d') + '.csv')#annotations file
    gtReader = csv.reader(gtFile, delimiter=';') #csv parser  annotations file.
    next(gtReader) # skip header.
    # loop over all images in current annotations file.
    for row in gtReader:
      images.append(plt.imread(prefix + row[0])) # 1th column is the filename.
      labels.append(int(row[7])) # 8th column is the label.
      tracks.append(int(row[0][:5]))
    gtFile.close()
  return np.array(images), np.array(labels), np.array(tracks)

def preprocess(path_gtsrb_train_dir, size=48):
  """
  Crop out image in bounding box, then resize new image to (size, size).
  """
  # path_gtsrb_dir = os.path.abspath(__file__ + '/../../../data/GTSRB')
  path_new_gtsrb_train_dir = \
  os.path.abspath(__file__ +
                  '/../../../data/GTSRB/Processed_Final_Training/images')

  # Crop, rescale and save images in new dir.
  # Loop over all 43 classes.
  for cls in range(NUM_CLASSES):
    # If not already done it, create new dir to store cropped and resized images.
    new_prefix = path_new_gtsrb_train_dir + '/' + format(cls, '05d') + '/'
    if not os.path.isdir(new_prefix):
      os.makedirs(new_prefix)
    # Read original GTSRB images.
    prefix = path_gtsrb_train_dir + '/' \
             + format(cls, '05d') + '/' # subdirectory for a specific class.
    metadata_file = prefix + 'GT-'+ format(cls, '05d') + '.csv' # annotations file.
    gtFile = open(metadata_file)
    gtReader = csv.reader(gtFile, delimiter=';') # csv parser for annotations file.
    next(gtReader) # skip header.
    # Loop over all images in current annotations file.
    for row in gtReader:
      old_image = Image.open(prefix + row[0]) # 1th col: filename.
      bounding_box = (int(row[3]), int(row[4]), int(row[5]), int(row[6]))
      new_image = old_image.crop(bounding_box) # 3rd-6th cols: coords of bounding box.
      new_image = new_image.resize((size, size))
      new_image.save(new_prefix + row[0]) # save cropped, resized image at new dir.
    gtFile.close()
    # Copy annotation file.
    new_metadata_file = new_prefix + 'GT-'+ format(cls, '05d') + '.csv'
    shutil.copy(metadata_file, new_metadata_file)

  return path_new_gtsrb_train_dir

def train_test_split(x_all, y_all, tracks, test_ratio=0.3):
  """
  For each class, reserve test_ratio amount of data as holdout test set based on tracks,
             i.e. data associated with some tracks appear only in train/valid,
                  data associated with other tracks appear only in test.
  """
  x_train, y_train, tracks_train, x_test, y_test, tracks_test = ([] for _ in range(6))
  for cls in range(NUM_CLASSES):
    # Select all images and tracks from a class.
    x_c = x_all[y_all == cls]
    tracks_c = tracks[y_all == cls]
    # Randomize tracks.
    num_tracks = np.max(tracks_c) + 1
    perm = np.random.permutation(num_tracks)
    num_tracks_test = int(num_tracks * test_ratio) # num of tracks only appear in test.
    perm_test = perm[:num_tracks_test] # first num_tracks_test tracks only appear in test.
    perm_train = perm[num_tracks_test:] # rest of tracks only appear in train/valid.

    # Split train/valid and test based on perm_train, perm_test and save.
    for track in perm_train:
      if len(x_train) == 0:
        x_train = x_c[tracks_c == track]
        y_train = np.repeat(cls, len(x_c[tracks_c == track]))
        tracks_train = tracks_c[tracks_c == track]
      else:
        x_train = np.concatenate((x_train, x_c[tracks_c == track]))
        y_train = np.concatenate((y_train, np.repeat(cls, len(x_c[tracks_c == track]))))
        tracks_train = np.concatenate((tracks_train, tracks_c[tracks_c == track]))
    for track in perm_test:
      if len(x_test) == 0:
        x_test = x_c[tracks_c == track]
        y_test = np.repeat(cls, len(x_c[tracks_c == track]))
        tracks_test = tracks_c[tracks_c == track]
      else:
        x_test = np.concatenate((x_test, x_c[tracks_c == track]))
        y_test = np.concatenate((y_test, np.repeat(cls, len(x_c[tracks_c == track]))))
        tracks_test = np.concatenate((tracks_test, tracks_c[tracks_c == track]))

  return x_train, y_train, tracks_train, x_test, y_test, tracks_test

def load_data(train_trim=1000) -> Tuple[
    Tuple[np.ndarray, # x_train TODO TYPE (num_images, 48, 48, 3) the pixels
          np.ndarray, # y_train ints shape (num_images) the class
          np.ndarray],# tracks of ints shape (num_images) the track id
                      # we will have multiple images with same class and track
    Tuple[np.ndarray, np.ndarray, np.ndarray]
]:
  """
  TODO want output as -0.5 0.5

  If not already stored locally, download GTSRB dataset.
  If not arealy done it, crop and resize images in GTSRB to 48x48.
   Then store new dataset.
  Return:
    (x_train, y_train, tracks_test)
    Possible to use a part of training dataset.
  """
  # Download.
  url = ('http://benchmark.ini.rub.de/Dataset/GTSRB_Final_Training_Images.zip',
         'http://benchmark.ini.rub.de/Dataset/GTSRB_Final_Test_Images.zip')
  start_time = time.time()
  path_train_dir, path_test_dir = dowload_dataset(url)
  print('Downloading datasets took {}s'.format(time.time()-start_time))

  # # Read original images and labels from training set (labels not available for test set).
  # start_time = time.time()
  # x_train, y_train, tracks = read_dataset(path_train_dir)
  # print('Reading datasets took {}s'.format(time.time()-start_time))
  # plt.imshow(x_train[20])
  # plt.show()

  # Crop then resize images in gtsrb.
  path_new_gtsrb_train_dir = \
  os.path.abspath(__file__ + '/../../../data/GTSRB/Processed_Final_Training/images')
  start_time = time.time()
  if not os.path.isdir(path_new_gtsrb_train_dir):
    path_new_gtsrb_train_dir = preprocess(path_train_dir, NEW_SIZE)
  else:
    print('Training set already processed.')
  print('Preprocess datasets took {}s'.format(time.time()-start_time))

  # Read pre-processed images and labels from training set (labels not available for test set).
  start_time = time.time()
  x_train, y_train, tracks = read_dataset(path_new_gtsrb_train_dir)
  print('Reading datasets took {}s'.format(time.time()-start_time))
  # print(x_train.shape, y_train.shape, tracks.shape)
  # plt.imshow(x_train[20])
  # plt.show()

  # Split training set to train/valid and test.
  start_time = time.time()
  x_train, y_train, tracks_train, x_test, y_test, tracks_test = \
  train_test_split(x_train, y_train, tracks, TEST_RATIO)
  print('Train/valid and test sets split took {}s'.format(time.time()-start_time))

  # Trim train dataset.
  train_range = slice(None, train_trim)

  # return ((make_float(x_train[train_range]), y_train[train_range], tracks_train[train_range]),
  #         (make_float(x_test), y_test, tracks_test))
  return (x_train[train_range], y_train[train_range], tracks_train[train_range]), \
         (x_test, y_test, tracks_test)


# For testing purpose.
if __name__ == '__main__':
  (x_train, y_train, tracks_train), (x_test, y_test, tracks_test) = load_data()

  # print(y_train[200])
  # print(tracks_train[200])
  # plt.imshow(x_train[200])
  # plt.show()

  # print(x_train.shape, y_train.shape, tracks_train.shape)
  # print(x_test.shape, y_test.shape, tracks_test.shape)

  # for cls in range(NUM_CLASSES):
  #   print(tracks_train[y_train==cls])
  #   print(tracks_test[y_test==cls])


  # File system:
  # - areadefense/
  #   - code/
  #     - data/
  #       mnist.py: load_data()
  #       generator.py: GenFactory
  #       gtsrb.py: load_data()
  #       gtsrb_generator.py
  #       util.py: make_float, img_to_str, print_imgs_in_rows, save_png, read_png
  #       - test/
  #         mnist.py
  #         generator.py
  #         gtsrb.py
  #         gtsrb_generator.py
  #         util.py
  #
  #     - kerasmods/
  #       mnist.py: load_data()
  #
  #     cnn.py
  #     gtsrb_cnn.py
  #
  #   - data/
  #     - GTSRB/
  #       - Final_Training/
  #         - images/...
  #       - Processed_Final_Training/
  #         - images/...
  #       - Final_Test/
  #         - images/...
