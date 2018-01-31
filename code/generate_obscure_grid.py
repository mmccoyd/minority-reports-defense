## Copyright (C) 2017, Xinyu Liu <xinyuliu@berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.
"""
Generates a grid of obscure images to illustrate the effect of dropout, 
i.e. zero-out (size, size) windows across an attack image with stride 1.
"""

import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pickle

from data import IM_SZ # 28


def compute_locations(size):
  """Compute locations of top-left pixel of obscure windows.
  """
  locations = []
  for row in range(IM_SZ-size+1):
    for col in range(IM_SZ-size+1):
      locations.append((row, col))
  return np.array(locations)

def make_mask_zero(size, loc):
  """Create a (size, size) zeroout window at loc on a (IM_SZ, IM_SZ) image. """
  mask_zero = np.ones((IM_SZ, IM_SZ))
  mask_zero[loc[0] : loc[0]+size, loc[1] : loc[1]+size] = 0
  return mask_zero

def make_obscure_img_grid(fname_att_img, obscure_size):
  """Create a grid of obscure images by droping out (obscure_size, obscure_size)
     windows across an attack image with stride 1. 
      fname_att_img: filename of pickle file used to store attack_image array.
  """
  attack_img = pickle.load(open(fname_att_img, 'rb'))
  # Set colormap such that digit is black, background is grey, dropout window is white.
  cmap = plt.cm.OrRd
  cmap.set_over(color='black')
  cmap.set_under(color='grey')
  # plt.imshow(attack_img, cmap=cmap, vmin=0, vmax=0.0000001)
  # plt.show()
  locations = compute_locations(obscure_size)

  fig, axes = plt.subplots(nrows=IM_SZ-obscure_size+1, ncols=IM_SZ-obscure_size+1,
                           figsize=(30, 30))
  fig.suptitle('Plot to illustrate the effect of droping out', y=0.9,
               fontsize=12)
  # Set tiles of boundary subplot to help locate dropout windows.
  for row in range(IM_SZ-obscure_size+1):
    axes[row][0].set_ylabel(str(row), fontsize=12)
  for col in range(IM_SZ-obscure_size+1):
    axes[IM_SZ-obscure_size][col].set_xlabel(str(col), fontsize=12)

  # Plot a grid of obscure images.
  for loc in locations:
    mask_zero = make_mask_zero(obscure_size, loc)
    obscure_img = np.multiply(attack_img, mask_zero)
    axis = axes[loc[0]][loc[1]]
    axis.get_xaxis().set_ticks([])
    axis.get_yaxis().set_ticks([])
    axis.imshow(obscure_img, cmap=cmap, vmin=0, vmax=0.001)
    # plt.imshow(obscure_img, cmap='gray')
  plt.show()


if __name__ == '__main__':
  fname_att_img = os.path.abspath(__file__ + '/../../../areadefense_experiments/center_paste/attack_img')
  make_obscure_img_grid(fname_att_img, 6)
