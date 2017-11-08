## Copyright (C) 2017, Xinyu Liu <xinyuliu@berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Test gtsrb_generator.py: split train and valid, and images and labels stay in sync.    
"""
# Add code direcotry to path, so import data works.
import os, sys
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__+'../../'))
sys.path.append(os.path.dirname(CURRENT_DIR))
# sys.path.append('/Users/JasonLiu/research/security/area_defense/areadefense/code/')

import h5py
import numpy as np
import matplotlib.pyplot as plt
from data.gtsrb import load_data
from data.gtsrb_generator import GenFactory
from data.util import print_imgs_in_rows

# import keras
# from keras.layers import Input, Activation
# from keras.models import Model
# from data import IM_SZ, IM_C, INPUT_SHAPE, NUM_LABELS
# from cnn import OurCNN

# CNN_NAME = 'LeNet'  # CNN 'BN' is not suited for small training sets.
# OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore.
# EPOCHS = 2  # enough to do better that chance.
# VERBOSE = True   # Could do quiet, but still print tensorflow compile warnings.
# TEMP_PERMUTE_FILE = 'temp_permute_tracks'
# TEST=True

def main():
  """Test generator output, by use of quickly trained model."""
  # pylint: disable=too-many-locals.

  path_gtsrb_cache = '/Users/JasonLiu/research/security/area_defense/areadefense/code/data/test/gtsrb_cache.h5'
  if os.path.isfile(path_gtsrb_cache):
    # Get GTSRB data from cache.
    print('Use cached GTSRB train and test data.')
    h5f = h5py.File(path_gtsrb_cache, 'r')
    x_train = h5f['x_train'][:]
    y_train = h5f['y_train'][:]
    tracks_train = h5f['tracks_train'][:]
    x_test = h5f['x_test'][:]
    y_test = h5f['y_test'][:]
    tracks_test = h5f['tracks_test'][:]
  else:
    # Get GTSRB data.
    x_train, y_train, tracks_train, x_test, y_test, tracks_test = load_data()

    # Save GTSRB data to cache.
    h5f = h5py.File('gtsrb_cache.h5', 'w')
    h5f.create_dataset('x_train', data = x_train)
    h5f.create_dataset('y_train', data = y_train)
    h5f.create_dataset('tracks_train', data = tracks_train)
    h5f.create_dataset('x_test', data = x_test)
    h5f.create_dataset('y_test', data = y_test)
    h5f.create_dataset('tracks_test', data = tracks_test)
    h5f.close()

  print('x_train shape: {}; x_test shape: {}'.format(x_train.shape, x_test.shape))
  # train data: 27929; test data: 11280; total: 39209.
  
  # Create generator.
  gen_fact = GenFactory(x_train, y_train, tracks_train, batch_size = 128, train_ratio = 0.9)

  # Test train generator 
  gen_train = gen_fact.train(True)
  train_batches = gen_fact.train_batches

  count = 0
  while True:
    print(count)
    try:
      x, y, track = next(gen_train)
      print(x.shape, y.shape, track.shape)
      plt.imshow(x[0])
      plt.show()

      print('y: {}, track: {}'.format(y[0], track[0]))
      count += 1
    except StopIteration:
      print('Reach end of GTSRB generator.')
      break

  # TODO: in each class, train, valid and test tracks add up to original number of tracks.

  # TODO: test with cnn_gtsrb
  # # Create tester.
  # genTest = GenTest(gen_fact)
  # gen_fact.randomize()

if __name__ == '__main__':
  main()
