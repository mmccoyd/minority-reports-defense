## util.py - Test util methods
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Exercise data/util.py
"""

import numpy as np # to make test image
import data.util

def test_save_read():
  """Save file, then read it."""

  # Make fake MNIST image
  img = np.zeros((28, 28), dtype=np.uint8)
  img[10:12, :] = 150
  img[14:16, :] = 255
  img = data.util.make_float(img)

  print('Print to console')
  print(data.util.img_to_str(img))

  # Save as png
  #data.util.save_png(img, 'train1_save_test')

  # Save as MNIST file
  print('Save as MNIST file')
  data.util.save_mnist(img, 'train1_save_test')

  # Read from MNIST file
  print('Read from MNIST file')
  img2 = data.util.read_mnist('train1_save_test')

  print('Print to console')
  print(data.util.img_to_str(img2))

if __name__ == '__main__':
  test_save_read()
