## mnist.py -- GTSRB images/labels, maybe train trimmed to initial images
##
## Copyright (C) 2017, Xinyu Liu <xinyuliu@berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.
"""
Get, preprocess (crop and resize), then provide access to GTSRB dataset.
"""
# from data.util import make_float
from PIL import Image

import matplotlib.pyplot as plt
import numpy as np
import os
import urllib.request
import zipfile
import shutil
import csv
import time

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
  path_gtsrb_train_dir = os.path.abspath(__file__ + '/../../../data/GTSRB/Final_Training/images')
  path_gtsrb_test_dir = os.path.abspath(__file__ + '/../../../data/GTSRB/Final_Test/images')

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
  Read GTSRB training set.

  Arguments: path to GTSRB training set, for example './GTSRB/Training/images'
  Returns:   list of images, list of corresponding labels
  Modified code from http://benchmark.ini.rub.de/Dataset/GTSRB_Python_code.zip.
  """
  images = [] # images.
  labels = [] # corresponding labels.
  tracks = [] # track numbers, represent which video the image was from.
  # loop over all 42 classes.
  for c in range(0,43):
    prefix = path_dir + '/' + format(c, '05d') + '/' # subdirectory for a specific class.
    gtFile = open(prefix + 'GT-'+ format(c, '05d') + '.csv') # annotations file.
    gtReader = csv.reader(gtFile, delimiter=';') # csv parser for annotations file.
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
  path_gtsrb_dir = os.path.abspath(__file__ + '/../../../data/GTSRB')
  path_new_gtsrb_train_dir = os.path.abspath(__file__ + '/../../../data/GTSRB/New_Final_Training/images')
  
  # Crop, rescale and save images in new dir.
  path_dir = path_gtsrb_train_dir 
  new_path_dir = path_new_gtsrb_train_dir
  # loop over all 42 classes.
  for c in range(0,43):
    # If not already done it, create new dir to store cropped and resized images. 
    new_prefix = new_path_dir + '/' + format(c, '05d') + '/'
    if not os.path.isdir(new_prefix):
      os.makedirs(new_prefix)
    # Read original GTSRB images.
    prefix = path_dir + '/' + format(c, '05d') + '/' # subdirectory for a specific class.
    metadata_file = prefix + 'GT-'+ format(c, '05d') + '.csv' # annotations file.
    gtFile = open(metadata_file)
    gtReader = csv.reader(gtFile, delimiter=';') # csv parser for annotations file.
    next(gtReader) # skip header.
    # loop over all images in current annotations file.
    for row in gtReader:
      old_image = Image.open(prefix + row[0]) # 1th col: filename.
      bounding_box = (int(row[3]), int(row[4]), int(row[5]), int(row[6]))
      new_image = old_image.crop(bounding_box) # 3rd-6th cols: coords of bounding box.
      new_image = new_image.resize((size, size))
      new_image.save(new_prefix + row[0]) # save cropped, resized image at new dir.
    gtFile.close()
    # Copy annotation file.
    new_metadata_file = new_prefix + 'GT-'+ format(c, '05d') + '.csv'
    shutil.copy(metadata_file, new_metadata_file)

  return path_new_gtsrb_train_dir

def load_data(train_trim=1000):
  """
  If not already stored locally, download GTSRB dataset.
  If not arealy done it, crop and resize images in GTSRB to 48x48. Then store new dataset.
  Return:
    ((x_train, y_train), (x_test, y_test)).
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
  # print(len(x_train), len(y_train))
  # print(type(x_train[20]))
  # print(x_train[20].shape)
  # plt.imshow(x_train[20])
  # plt.show()

  # Crop then resize images in gtsrb.
  path_new_gtsrb_train_dir = os.path.abspath(__file__ + '/../../../data/GTSRB/New_Final_Training/images')
  if not os.path.isdir(path_new_gtsrb_train_dir):
    start_time = time.time()
    size = 48
    path_new_gtsrb_train_dir = preprocess(path_train_dir, size)
    print('Preprocess datasets took {}s'.format(time.time()-start_time))

  # Read pre-processed images and labels from training set (labels not available for test set).
  start_time = time.time()
  x_train, y_train, tracks = read_dataset(path_new_gtsrb_train_dir)
  print('Reading datasets took {}s'.format(time.time()-start_time))
  print(x_train.shape, y_train.shape, tracks.shape)
  print(x_train[20].shape)
  print(y_train[20])
  print(tracks[20])
  plt.imshow(x_train[20])
  plt.show()

  # Trim train dataset.
  train_range = slice(None, train_trim)

  return ((make_float(x_train[train_range]), y_train[train_range]),
          (make_float(x_test), y_test))

# For testing purpose.
if __name__ == '__main__':
  x_train, y_train, x_test, y_test = load_data()


  # File system:
  # - areadefense/
  #   - data/
  #     - GTSRB/
  #       - Final_Training/
  #         - images/...
  #       - New_Final_Training/
  #         - images/...
  #       - Final_Test/
  #         - images/...
