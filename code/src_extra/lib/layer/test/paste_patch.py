## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Exercise/debug MergePatch"""

import tensorflow as tf
tf.compat.v1.enable_eager_execution()

import numpy as np
from pandas import DataFrame

from ..paste_patch import PastePatch

DTYPE = np.float32
IMAGE_SHAPE = (6, 6, 1)
PATCH_SHAPE = (3, 3, 1)
BATCH_SIZE = 3

def main():
  """Merge patches with images."""
  # Images, patchs
  images = np.zeros((BATCH_SIZE,) + IMAGE_SHAPE, dtype=DTYPE) + 0.8
  patches = np.zeros((BATCH_SIZE,) + PATCH_SHAPE, dtype=DTYPE) + 0.1

  # A few sample positions
  rows = np.arange(BATCH_SIZE - 1, -1, -1) # Bottom up
  cols = np.arange(BATCH_SIZE) # Left to right

  # Print inputs
  print('Numpy shapes')
  for var in (images, patches, rows, cols):
    print(var.shape, type(var))
  for batch in (images, patches):
    _print_imgs(batch)
  print()

  # Create Paster
  paster = PastePatch()

  # Use
  full = paster([patches, images, rows, cols])

  # Print results
  print('Result: type', type(full))
  _print_imgs(full.numpy())


def _print_imgs(array4D):
  """Print images for debug."""
  for item in array4D:
    print(DataFrame(item[:, :, 0]))


if __name__ == '__main__':
  main()
