# The German Traffic Sign Recognition Benchmark
#
# sample code for reading the traffic sign images and the
# corresponding labels
#
# example:
#
# trainImages, trainLabels = readTrafficSigns('GTSRB/Training')
# print len(trainLabels), len(trainImages)
# plt.imshow(trainImages[42])
# plt.show()
#
# have fun, Christian

"""
Modified code to iterate over train set to read the images
  and the corresponding class id and track id.
  and some DEBUG prints
Original code from
  http://benchmark.ini.rub.de/Dataset/GTSRB_Final_Training_Images.zip
  No license found.
"""
import os
import csv

import imageio
import numpy as np

NUM_LABELS = 43 # Duplicates constant in data.set_gtsrb. Avoids circular import.
DEBUG = True

def read_dataset(path_dir):
  """
  Read GTSRB training set, which contains 39,209 train samples.

  Args: path to GTSRB train set, e.g. '../data/GTSRB/Final_Training/images'
  Returns:   list of images, list of corresponding labels and track ids.
  """
  images = [] # images.
  labels = [] # corresponding labels.
  tracks = [] # track numbers, represent which video the image was from.
  # Loop over all 43 classes.
  for cls in range(NUM_LABELS):
    prefix = path_dir + '/' + format(cls, '05d') + '/' # subdir for a class.
    gt_file = open(prefix + 'GT-'+ format(cls, '05d') + '.csv')#annotation file
    gt_reader = csv.reader(gt_file, delimiter=';') # csv parser annotation file
    next(gt_reader) # skip header.
    # Loop over all images in current annotation file.
    for row in gt_reader:
      images.append(imageio.imread(prefix + row[0])) # 1th column is filename.
      labels.append(int(row[7])) # 8th column is the label.
      tracks.append(int(row[0][:5]))
    gt_file.close()

  images, labels, tracks = np.array(images), np.array(labels), np.array(tracks)

  if DEBUG:
    print('readTrafficSigns sizes images {}, labels {}, tracks {}'.format(
      images.shape, labels.shape, tracks.shape))

  return images, labels, tracks

def read_processed_dataset(path_dir):
  """
  Read processed GTSRB train set, which contains 39,209 train samples.
  The processed GTSRB does not have an annotation file for each class as
  in original GTSRB dataset.

  Args: path to GTSRB train set,
        e.g. '../data/GTSRB/Processed_Final_Training/images'
  Returns:  (np.array images, np.array corresponding labels, np.arry track ids)
     E.g. (np.array([  <20>,  <20>, ...,  <20>, ...,  <30>,  <30>, ...]),
           np.array([ 00000, 00000, ..., 00000, ..., 00001, 00001, ...]),
           np.array([ 00000, 00000, ..., 00001, ..., 00000, 00000, ...]))
  """
  images = [] # images.
  labels = [] # corresponding labels.
  tracks = [] # track numbers, represent which video the image was from.

  # get immediate child subdirectories, as class ids
  class_dirs = next(os.walk(path_dir))[1]
  class_dirs.sort()

  # Loop over all 43 class directories.
  for cls in class_dirs:
    path_cls = os.path.join(path_dir, cls)

    # Loop over all images in a class directory.
    image_files = os.listdir(path_cls)
    image_files.sort()
    for img in image_files:
      if img.endswith('.ppm'): # skip DOS etc. files.
        path_img = os.path.join(path_cls, img)

        images.append(imageio.imread(path_img))
        labels.append(int(cls[:5])) #class name: first 5 chars of class dirname
        tracks.append(int(img[:5])) #track id: first 5 chars of image filename.

  images, labels, tracks = np.array(images), np.array(labels), np.array(tracks)

  if DEBUG:
    print('readTrafficSigns.py: sizes images {}, labels {}, tracks {}'.format(
      images.shape, labels.shape, tracks.shape))

  return images, labels, tracks
