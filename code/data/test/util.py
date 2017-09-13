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

def test_png_save_read():
  """Save file, then read it."""

  # Make fake MNIST image, that avoids 0 and 255 to test intensity re-scale bug
  orig = np.zeros((28, 28), dtype=np.uint8)
  orig[:, :] = 30
  orig[10:12, :] = 90
  orig[14:16, :] = 200
  orig = data.util.make_float(orig)

  #print('Print to console\n', data.util.img_to_str(orig))

  # Save as png
  print('Save as PNG')
  data.util.save_png(orig, 'train1_save_test')

  # Read from PNG
  print('Read from PNG')
  png = data.util.read_png('train1_save_test')

  #print('Print to console\n', data.util.img_to_str(png))

  # Assert close to the same
  np.testing.assert_allclose(orig, png, verbose=True)
  print('Assert as all close passed')

if __name__ == '__main__':
  test_png_save_read()
