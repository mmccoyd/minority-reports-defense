## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Exercise the data/mnist as a test.

Confirm that array indexing is [row, col].
"""

import tensorflow.keras.datasets.mnist

import data.mnist

from data.util import img_to_str, print_imgs_in_rows


TEST_KERAS_LOAD = False

def print_mod(mod):
  print(mod.__name__, mod.__version__)

def test_code():
  """Print values."""

  # Keras cache dir
  if TEST_KERAS_LOAD:
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    print('Keras load')
    print('type of train image', type(x_train))
    print('type of train label', type(y_train))
    print('images shape:', x_train.shape,
          'labels shape:', y_train.shape,
          'test images shape', x_test.shape,
          'test labels shape', y_test.shape)

  # Our hacked cache dir
  (x_train, y_train), (x_test, y_test) = data.mnist.load_data()

  print('Our load')
  print(type(x_train))
  print(type(y_train))
  print(x_train.shape, y_train.shape, x_test.shape, y_test.shape)

  print('first labels', y_train[0:10])
  print_imgs_in_rows(x_train[0:10])

  print('top 2/3 of image',
        img_to_str(x_train[0, 0:20]),
        '\nEnd image')

  print('left 1/2 of image',
        img_to_str(x_train[0, :, 0:14]),
        '\nEnd image')


if __name__ == '__main__':
  test_code()
