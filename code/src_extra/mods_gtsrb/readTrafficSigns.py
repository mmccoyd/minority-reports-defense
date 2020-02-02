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

# Duplicates constant in data.set_gtsrb. Avoids circular import.
NUM_IMAGES = 39209 # So we can preallocate array. From results and publications
SIZE = 48
CHANNELS = 3
NUM_LABELS = 43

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

  Slow, like 15-30 seconds. Likely from reading 40K separate files from disk.
  """
  images = np.zeros((NUM_IMAGES, SIZE, SIZE, CHANNELS), dtype=np.uint8)
  labels = np.zeros((NUM_IMAGES,), dtype=np.uint64)
  tracks = np.zeros((NUM_IMAGES,), dtype=np.uint64)# which video image was from.

  # get immediate child subdirectories, as class ids
  class_dirs = next(os.walk(path_dir))[1]
  class_dirs.sort()

  # Loop over all 43 class directories.
  cnt = 0
  for cls in class_dirs:
    cls_path = os.path.join(path_dir, cls)
    cls_int = int(cls[:5]) # class name: first 5 chars of class dirname

    # Loop over sorted .ppm image files in class directory.
    img_names = [name for name in os.listdir(cls_path)
                     if name.endswith('.ppm')]
    img_names.sort()
    for img_name in img_names:
      img_path = os.path.join(cls_path, img_name)
      track_id = int(img_name[:5]) #track id: first 5 chars of image filename.

      images[cnt] = imageio.imread(img_path)
      labels[cnt] = cls_int
      tracks[cnt] = track_id
      cnt += 1

  if DEBUG:
    print('readTrafficSigns.py:')
    print('  sizes: images {}, labels {}, tracks {}'.format(
      images.shape, labels.shape, tracks.shape))
    #print('  dtypes: images {}, labels {}, tracks {}'.format(
    #  images.dtype, labels.dtype, tracks.dtype))

  return images, labels, tracks
