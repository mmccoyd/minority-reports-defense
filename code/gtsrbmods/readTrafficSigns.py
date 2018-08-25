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
Original code from
  http://benchmark.ini.rub.de/Dataset/GTSRB_Final_Training_Images.zip
  No license found.
"""
import csv
import matplotlib.pyplot as plt
import numpy as np

NUM_CLASSES = 43 # GTSRB has 43 classes, labelled 0 - 42.

def read_dataset(path_dir):
  """
  Read GTSRB training set, which contains 39,209 train samples.

  Arguments: path to GTSRB training set, for example './GTSRB/Training/images'
  Returns:   list of images, list of corresponding labels and track ids.
  """
  images = [] # images.
  labels = [] # corresponding labels.
  tracks = [] # track numbers, represent which video the image was from.
  # loop over all 43 classes.
  for cls in range(NUM_CLASSES):
    prefix = path_dir + '/' + format(cls, '05d') + '/' # subdir for a class.
    gt_file = open(prefix + 'GT-'+ format(cls, '05d') + '.csv')#annotations file
    gt_reader = csv.reader(gt_file, delimiter=';') #csv parser  annotations file.
    next(gt_reader) # skip header.
    # loop over all images in current annotations file.
    for row in gt_reader:
      images.append(plt.imread(prefix + row[0])) # 1th column is the filename.
      labels.append(int(row[7])) # 8th column is the label.
      tracks.append(int(row[0][:5]))
    gt_file.close()
  return np.array(images), np.array(labels), np.array(tracks)
