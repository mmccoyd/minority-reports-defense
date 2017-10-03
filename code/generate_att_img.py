## Copyright (C) 2017, Xinyu Liu <xinyuliu@berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.
"""
Generates normal image, target image and attack image based on
given normal and target labels to demonstrate center paste attack on a single image.
"""

import numpy as np
import matplotlib.pyplot as plt
import data.mnist

from data import IM_SZ #28

NORMAL_LABEL = 1
TARGET_LABEL = 8
CENTER_SIZE = 10

def make_mask_zero(top_left):
  """A (CENTER_SIZE x CENTER_SIZE) mask to zero out center area of the original image. """
  mask_zero = np.ones((IM_SZ, IM_SZ))

  for i in range(CENTER_SIZE):
    for j in range(CENTER_SIZE):
      x = top_left[0] + i
      y = top_left[1] + j
      mask_zero[x][y] = 0

  return mask_zero

def make_mask_one(top_left):
  """A (CENTER_SIZE x CENTER_SIZE) mask to crop out center area of the target image. """
  mask_one = np.zeros((IM_SZ, IM_SZ))

  for i in range(CENTER_SIZE):
    for j in range(CENTER_SIZE):
      x = top_left[0] + i
      y = top_left[1] + j
      mask_one[x][y] = 1

  return mask_one

def make_target_center(target_image, mask_one):
  """The (CENTER_SIZE x CENTER_SIZE) center area of the target_image. """
  return np.multiply(target_image, mask_one)

if __name__ == '__main__':
  (x_train, y_train), (_x_test, _y_test) = data.mnist.load_data()
  perm = np.random.permutation(y_train.size)
  x = x_train[perm]
  y = y_train[perm]
  normal_image = x[np.where(y == NORMAL_LABEL)][0]
  target_image = x[np.where(y == TARGET_LABEL)][0]

  normal_image = normal_image.reshape((IM_SZ, IM_SZ))
  target_image = target_image.reshape((IM_SZ, IM_SZ))

  top_left = (int(IM_SZ/2)-int(CENTER_SIZE/2),
              int(IM_SZ/2)-int(CENTER_SIZE/2))
  mask_zero = make_mask_zero(top_left)
  mask_one = make_mask_one(top_left)
  attack_image = np.multiply(normal_image, mask_zero)
  target_center = make_target_center(target_image, mask_one)
  attack_image = np.add(attack_image, target_center)

  fig, axes = plt.subplots(nrows=1, ncols=3)
  axes[0].set_title('Normal Image w/ Label: {}.'.format(NORMAL_LABEL))
  axes[0].imshow(normal_image, cmap='gray')
  axes[1].set_title('Target Image w/ label: {}.'.format(TARGET_LABEL))
  axes[1].imshow(target_image, cmap='gray')
  axes[2].set_title('Attack Image')
  axes[2].imshow(attack_image, cmap='gray')
  plt.show()
