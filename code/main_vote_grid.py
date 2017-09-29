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

# IMPORT_FILE = "../results/2017_08_24_Thu_195817_PDT.txt"
IMPORT_FILE = "../results/2017_09_19_Tue_094450_PDT_predictAttack.txt"
IMPORT_FILE = "../results/2017_09_18_Mon_233223_PDT_predictLog.txt"
OUTPUT_FILE = IMPORT_FILE[:-4] + "_CrossEntropies.txt"



def create_cross_entropy_grid(size, predictions):
  """
  Creates the cross-entropy grid

  Inputs: size: size of voting window
          predictions: 3D numpy array.
  Returns: a 3D cross entropy grid that preserves order of data

  """
  #Obtain the number of elements in validation set
  num_predictions = len(predictions[0][0])

  #Create array to hold all cross-entropy values across all images
  cross_entropy_grid = []


  #Loop through all the images in validation set
  for image_num in range(num_predictions):
    #Obtain the image_num-th image
    image = predictions[..., image_num]

    cross_entropy_image = cross_entropy_per_image(size, image)

    cross_entropy_grid.append(cross_entropy_image)

  return cross_entropy_grid


def cross_entropy_per_image(size, image):
  """
  Returns a cross-entropy grid of the image
  Inputs: size: size of voting window
          image: a 2D numpy array of classifications for an image
  Returns: a cross entropy grid for the given image classification
  """

  #Get number of occurences of each prediction on entire image
  unique, counts = np.unique(image, return_counts=True)

  #Obatain the distribution of predictions for the entire image
  outside_distr = dict(zip(unique, counts))

  cross_entropy_image = []

  #Loop through all the pixels
  for x in range(len(image) - size + 1):

    cross_entropy_row = []
    for y in range(len(image[0]) - size + 1):

      #Create a dictionary for distribution q
      inside_distr = dict()

      for i in range(size):
        for j in range(size):
          val = image[x + i][y + j]

          if val not in inside_distr:
            inside_distr[val] = 0
          inside_distr[val] += 1

      #We need to subtract the counts occuring the inside distribution from the outside distribution
      for item in inside_distr:
        outside_distr[item] -= inside_distr[item]

      #Convert each into probability distribution
      for distr in [inside_distr, outside_distr]:
        total = sum(list(distr.values()))
        for key in distr:
          distr[key] = distr[key] / total


      #Calculate the cross-entropy
      all_dicts = [outside_distr, inside_distr]
      all_keys = reduce(set.union, map(set, map(dict.keys, all_dicts)))

      cross_entropy_val = 0

      for key in all_keys:
        if key not in outside_distr or key not in inside_distr:
          continue
        cross_entropy_val += -1 * outside_distr[key] * math.log(inside_distr[key])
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

def parse_input_file(args):
  """
  Parses input file
  """

  voting_window_size = args.size

  with open(IMPORT_FILE, 'r') as input_data:
    lines = input_data.readlines()

  with open(OUTPUT_FILE, 'w') as output_file:


    count = 0 #Used to count repeats
    for i in range(len(lines)):
      if "Predicted grid" in lines[i]:
        cross_entropy_grid = create_cross_entropy_grid(voting_window_size, \
                                          np.array(literal_eval(lines[i+1])))
        max_entropy_list, max_entropy_percentile = calc_max_cross_entropy(cross_entropy_grid,\
                                                       args.perc)
        print(max_entropy_percentile)

        output_file.write(str(max_entropy_list) + "\n")
        output_file.write(str(max_entropy_percentile)  + "\n")
        count += 1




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
