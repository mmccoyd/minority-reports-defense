## Copyright (C) 2017, Xinyu Liu <xinyuliu@berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Test gtsrb_generator.py: split train|valid, and images and labels stay in sync.
"""

import os

import h5py
import matplotlib.pyplot as plt
import numpy as np

from data.set_gtsrb import load_data, REC_TYPE
from data.generator_gtsrb import GenFactory
from data.util import box_graph_gtsrb_split

def test_load():
  """Test generator creation with some data prints."""
  (x_train, y_train, tracks_train), (x_test, y_test, tracks_test) = load_data()
  gen_fact = GenFactory(x_train, y_train, tracks_train, REC_TYPE)

  gen_fact.split_and_randomize()
  print("data.test.generator_gtsrb first ids\n", gen_fact.get_data().id[0:10])
  box_graph_gtsrb_split(gen_fact.get_data(True), gen_fact.get_data(False))

  gen_fact.split_and_randomize()
  print("data.test.generator_gtsrb first ids\n", gen_fact.get_data().id[0:10])
  box_graph_gtsrb_split(gen_fact.get_data(True), gen_fact.get_data(False))

def tester():
  """Test generator output, by use of quickly trained model."""

  path_gtsrb_cache = '../../data/test/gtsrb_cache.h5'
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
    (x_train, y_train, tracks_train), (
      x_test, y_test, tracks_test) = load_data()

    # Save GTSRB data to cache.
    os.makedirs(os.path.dirname(path_gtsrb_cache), exist_ok=True)
    h5f = h5py.File(path_gtsrb_cache, 'w')
    h5f.create_dataset('x_train', data=x_train)
    h5f.create_dataset('y_train', data=y_train)
    h5f.create_dataset('tracks_train', data=tracks_train)
    h5f.create_dataset('x_test', data=x_test)
    h5f.create_dataset('y_test', data=y_test)
    h5f.create_dataset('tracks_test', data=tracks_test)
    h5f.close()

  print('x_train shape: {}; x_test shape: {}'.format(x_train.shape,
                                                     x_test.shape))
  # train data: 27929; test data: 11280; total: 39209.

  # Create generator.
  gen_fact = GenFactory(x_train, y_train, tracks_train, batch_size=128,
                        train_ratio=0.8)
  gen_fact.split_and_randomize()

  # Test train generator
  gen_train = gen_fact.train(True)

  count = 0
  while count < 100: # Used to be while True
    print(count)
    try:
      x_batch, y_batch, track = next(gen_train)
      print(x_batch.shape, y_batch.shape, track.shape)

      # plt.imshow(x_batch[0])
      # plt.show()
      # print('y: {}, track: {}'.format(y_batch[0], track[0]))
      count += 1
    except StopIteration:
      print('Reach end of GTSRB generator.')
      break

  # TODO: in each class, train, valid and test tracks
  # add up to original number of tracks.

  # TODO: test with cnn_gtsrb
  # # Create tester.
  # genTest = GenTest(gen_fact)
  # gen_fact.randomize()


def main():
  test_load()
  #tester()

if __name__ == '__main__':
  main()
