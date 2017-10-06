## main_vote_grid.py -- Evaluates classification output file using cross entropies
##
## Copyright (C) 2017, Won Park <wonpark@berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Evaluates classification output file using cross entropies
"""

import argparse
from ast import literal_eval

from functools import reduce
import math

import numpy as np
import matplotlib.pyplot as plt

# IMPORT_FILE = "../results/2017_08_24_Thu_195817_PDT.txt"
IMPORT_FILE = "../results/grids_20171001_113019_tr20000_rep3_ep30.npz"
OUTPUT_FILE = IMPORT_FILE[:-4] + "_CrossEntropies.txt"



def create_cross_entropy_grid(size, predictions, use_softmax=True):
  """
  Creates the cross-entropy grid

  Inputs: size: size of voting window
          predictions: 3D numpy array.
  Returns: a 3D cross entropy grid that preserves order of data

  """
  #Create array to hold all cross-entropy values across all images
  cross_entropy_grid = []

  
  #Loop through all the images in validation set
  for image in predictions:
    if use_softmax:
      cross_entropy_image = cross_entropy_per_image_softmax(size, image)
    else:
      cross_entropy_image = cross_entropy_per_image(size, image)

    cross_entropy_grid.append(cross_entropy_image)

  print(np.shape(cross_entropy_grid))
  return cross_entropy_grid


def cross_entropy_per_image(size, image):
  """
  Returns a cross-entropy grid of the image
  Inputs: size: size of voting window
          image: a 3D numpy array of softmax classifications for an image
  Returns: a cross entropy grid for the given image classification
  """

  #Convert form softmax to single value
  image = np.argmax(image, 2)

  cross_entropy_image = []

  #Loop through all the pixels
  for y in range(len(image) - size + 1):

    cross_entropy_row = []
    for x in range(len(image[0]) - size + 1):

      mask_rows = []
      mask_columns = []

      for j in range(size):
        for i in range(size):
          mask_rows.append(x + i)
          mask_columns.append(y+j)


      mask_array_outside = np.zeros((len(image), len(image[0])) , dtype=bool)
      mask_array_outside[mask_rows, mask_columns] = True

      mask_array_inside = np.logical_not(mask_array_outside)


      outside_window = np.ma.masked_array(image, mask_array_outside)
      inside_window = np.ma.masked_array(image, mask_array_inside)

      #Flatted array and get rid of Mask
      flat_outside = np.ma.MaskedArray.compressed(outside_window)
      flat_inside = np.ma.MaskedArray.compressed(inside_window)


      #Obtain a probability distribution
      values, counts = np.unique(flat_outside, return_counts=True)
      prob = [count / len(flat_outside) for count in counts]
      outside_dist = dict(zip(values, prob))
  
      values, counts = np.unique(flat_inside, return_counts=True)
      prob = [count / len(flat_inside) for count in counts]
      inside_dist = dict(zip(values, prob))      


      cross_entropy_val = 0

      for value in outside_dist.keys():
        if value in inside_dist:
          cross_entropy_val -= outside_dist[value] * math.log(inside_dist[value])

      cross_entropy_row.append(cross_entropy_val)

    cross_entropy_image.append(cross_entropy_row)

  return cross_entropy_image

def cross_entropy_per_image_softmax(size, image):
  """
  Returns a cross-entropy grid of the image
  Inputs: size: size of voting window
          image: a 3D numpy array of softmax classifications for an image
  Returns: a cross entropy grid for the given image classification
  """


  cross_entropy_image = []

  #Loop through all the pixels
  for y in range(len(image) - size + 1):

    cross_entropy_row = []
    for x in range(len(image[0]) - size + 1):


      mask_rows = []
      mask_columns = []

      for j in range(size):
        for i in range(size):
          mask_rows.append(x + i)
          mask_columns.append(y+j)


      mask_array_outside = np.zeros((len(image), len(image[0]), len(image[0][0])) , dtype=bool)
      mask_array_outside[mask_rows, mask_columns] = True

      mask_array_inside = np.logical_not(mask_array_outside)


      outside_window = np.ma.masked_array(image, mask_array_outside)
      inside_window = np.ma.masked_array(image, mask_array_inside)

    

      outside_dist = np.ma.average(outside_window, axis=(0,1))
      inside_dist = np.ma.average(inside_window, axis=(0,1))
      
      cross_entropy_val = 0

      for i in range(len(outside_dist)):
        if outside_dist[i] != 0 and inside_dist[i]!= 0:
          cross_entropy_val -= outside_dist[i] * math.log(inside_dist[i])

      cross_entropy_row.append(cross_entropy_val)

    cross_entropy_image.append(cross_entropy_row)

  return cross_entropy_image

def calc_max_cross_entropy(grid, perc):
  """
  Ouputs the n-th percentile cross entropy value across the max of all images
  Input: A cross entropy grid
  Output: A list of max cross entropies
          The perc-th percentile
  """
  #Collect list of max cross_entropy per image
  max_entropies = []

  for image in grid:
    max_entropy_val = np.amax(np.array(image))
    max_entropies.append(max_entropy_val)

  return max_entropies, np.percentile(max_entropies, perc)


def plot_percentiles(max_percentiles=None):
  if max_percentiles == None:
    with open(OUTPUT_FILE, 'r') as fil:
      contents = fil.readlines()[0]
  max_percentiles = contents
  print(len(max_percentiles))
  # plt.hist(max_percentiles,bins='sqrt')
  # plt.save('foo.png')
  # plt.show()

def parse_input_file(args):
  """
  Parses input file
  """

  voting_window_size = args.size

  #Read .npz file
  input_data = np.load(IMPORT_FILE)

  cross_entropy_grid = create_cross_entropy_grid(voting_window_size, input_data["grid0"])
  
  # with open(OUTPUT_FILE, 'w') as output_file:
  #   max_entropy_list, max_entropy_percentile = calc_max_cross_entropy(cross_entropy_grid,\
  #                                                  args.perc)
  #   print(max_entropy_percentile)

  #   output_file.write(str(max_entropy_list) + "\n")
  #   output_file.write(str(max_entropy_percentile)  + "\n")




def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(add_help=True, description=__doc__)
  parser.add_argument(
    '-size', type=int,
    default=3,  # 10 works, 20 good, 30-40 max for MNIST
    help="Number of training steps.",
  )

  parser.add_argument(
    '-perc', type=float,
    default=99.99,  # 10 works, 20 good, 30-40 max for MNIST
    help="Number of training steps.",
  )

  args = parser.parse_args()

  parse_input_file(args)

if __name__ == '__main__':
  parse_args()
  # plot_percentiles()
