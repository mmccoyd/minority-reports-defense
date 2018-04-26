## main_search_attack.py -- 
##
## Copyright (C) 2017, Won Park <wonpark@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Version 3

This file calculates the metric "Unanimous Vote"
Under this methdology, the prediction grid is used to search for majority decision.
If there exists only 1 majority AND its occurence is above attack threshold, the output is no attack.

Note: Low attack_thresholds = more images will be noted as attacks.

If it is determined to be under attack, each voting grid is searched for where a certain threshold of elements
in the voting grid disagree with the majority decision. 

In essence, we are looking for a "unanimous vote" that would ouput correctly despite presence of an attack
"""

import re
import argparse
from ast import literal_eval

from functools import reduce
import math

import numpy as np
import matplotlib.pyplot as plt


# IMPORT_FILE = "./grids_20171001_113019_tr20000_rep3_ep30.npz"
IMPORT_FILE = "./attacks_20171018_144544_grids_20171018_145946_doall.npz"
# IMPORT_FILE = "../results/models_20171018_010522_trimNone_r1_ep30_doall_grids_20171018_115427_doall.npz"
OUTPUT_FILE = IMPORT_FILE[:-4] + "_UnanimousDecision.txt"

#CONSTANTS. Do not modify.
CODE_NO_ATTACK = "No Attack"
CODE_MULITPLE = "Multiple Modes"
CODE_ATTACK = "Under Attack"

NO_ATTACK_CORRECT = "No Attack. Correct Prediction"
ATTACK_CORRECT = "Attack. Correct Prediction"

def create_cross_entropy_grid(size, predictions, true_labels, threshold_decision, threshold_attack):
  """
  Creates the cross-entropy grid
  Inputs: size: size of voting window
    predictions: 3D numpy array. 
    true_labels: numpy array of true labels of images
    threshold_decision: threshold for how many votes should be in a window
    threshold_attack: threshold for how many votes in the image can not be the mode
  Returns: a 3D cross entropy grid that preserves order of data
  """
  #Obtain the number of elements in validation set
  num_predictions = len(predictions)

  #Create dictionary to hold results
  overall_results = {CODE_NO_ATTACK: 0, NO_ATTACK_CORRECT: 0, \
                  CODE_MULITPLE: 0, \
                  CODE_ATTACK: 0, ATTACK_CORRECT: 0, "Total": num_predictions}

  #Loop through all the images in validation set
  for image_num in range(num_predictions):
    #Obtain the "image_num"-th image
    image = predictions[image_num]
    image = np.argmax(image, 2)

    correct_label = true_labels[image_num]

    result, return_code = search_for_attack(size, image, threshold_attack,\
                                         threshold_decision)

    #Classify results appropriately
    if return_code == CODE_NO_ATTACK:
      overall_results[CODE_NO_ATTACK] += 1

      if result == correct_label:
        overall_results[NO_ATTACK_CORRECT] += 1


    elif return_code == CODE_MULITPLE:
      overall_results[CODE_MULITPLE] += 1

    elif return_code == CODE_ATTACK:
      overall_results[CODE_ATTACK] += 1

      if len(result) == 1 and result.pop() == correct_label:
        overall_results[ATTACK_CORRECT] += 1

  return overall_results


def search_for_attack(size, image, threshold_attack, threshold_decision):
  """
  Method that searches for an attack given 3D numpy array of image.

  Inputs: size: size of voting window
    image: 3D numpy array of image. 
    threshold_decision: threshold for how many votes should be in a window
    threshold_attack: threshold for how many votes in the image can not be the mode
  Returns: result of votes, return code
  """

  image_decision = set()

  num_decisions = image.shape[0] * image.shape[1]

  if threshold_attack <= 0:
    threshold_attack = num_decisions + threshold_attack

  else:
    threshold_attack = int(num_decisions * threshold_attack)


  if threshold_decision <= 0:
    threshold_decision = size * size + threshold_decision
  else:
    threshold_decision = int(threshold_decision * size * size)
      
  #Determine the counts of the decisions for the image:
  unique_values, positions = np.unique(image, return_inverse=True)
  counts = np.bincount(positions)
  
  count_dictionary = dict(zip(unique_values, counts))
  max_occurence = max(counts)

  most_frequent_decisions = [x for x in count_dictionary.keys() \
                              if count_dictionary[x] == max_occurence]

  
  if len(most_frequent_decisions) > 1:
    return most_frequent_decisions, CODE_MULITPLE

  if len(most_frequent_decisions) == 1 and max_occurence >= threshold_attack:
    return most_frequent_decisions[0], CODE_NO_ATTACK

  #We must be under attack.

  image_decision = set()
  #Slide the voting window along
  for x in range(len(image) - size + 1):
    for y in range(len(image[0]) - size + 1):
        
        voting_window_results = dict()

        #Iterate through the voting window
        for i in range(size):
          for j in range(size):
              val = image[x + i][y + j]

              if val not in voting_window_results:
                voting_window_results[val] = 0
              voting_window_results[val] += 1

        #Check threshold is met
        majority_decision = max(voting_window_results, key=voting_window_results.get)
        count = voting_window_results[majority_decision]

        if count >= threshold_decision and \
            majority_decision != most_frequent_decisions[0]:

            image_decision.add(majority_decision)

  return image_decision, CODE_ATTACK

def rolling_score(size, predictions, threshold_decision, max_threshold = 100):
  """
  Returns an array for every threshold value, how many images were recorded as "No Attack"

  Inputs: size: size of voting window
    image: 3D numpy array of image. 
    threshold_decision: threshold for how many votes should be in a window
    threshold_attack: threshold for how many votes in the image can not be the mode
  Returns: 
    An array of length equal to the number of predictions.
    Each element in the array is equal to the score. 
  """

  #Obtain the number of elements in validation set
  num_predictions = len(predictions)
  print(num_predictions)

  final_score = []

  for threshold in range(0, max_threshold):
  #Loop through all the images in validation set
    print(threshold)

    count = 0 

    for image_num in range(num_predictions):

      #Obtain the "image_num"-th image
      image = np.argmax(predictions[image_num], 2)

      result, return_code = search_for_attack(size, image, -1 * threshold,\
                                           threshold_decision)
      if return_code == CODE_NO_ATTACK:
        count += 1

    final_score.append(float(count) / num_predictions)

  return final_score


def rolling_score_single_image(size, image, threshold_decision, max_threshold = 100):
  """
  Calculates the "score" of every prediction.
  The score is the lowest attack_threshold at which the image is predicted to be not an attack


  Note: Low attack_thresholds = image more likely to be flagged as attack

  Inputs: 
    size: size of voting window
    image: 3D numpy array of image. 
    threshold_decision: threshold for how many votes should be in a window
    threshold_attack: threshold for how many votes in the image can not be the mode
  Returns: 
    An array of length equal to the number of predictions.
    Each element in the array is equal to the score. 
  """
  #Check for lowest threwhold value in which output is "No Attack"
  for threshold in range(0, max_threshold):
    result, return_code = search_for_attack(size, image, -1 * threshold, threshold_decision)
    if return_code == CODE_NO_ATTACK:
      return threshold

  return max_threshold

def parse_input_file(args):
  """
  Parses input file
  """

  # Read .npz file
  input_data = np.load(IMPORT_FILE)
  print(input_data.keys())
  config = input_data['config'][0].view(np.recarray)

  window_size = 0
  num_repeats = 0

  voting_window_size = args.size

  #Intend to hold results for every repeat
  repeat_data = []

  for rep in range(1):
    #Obtain numpy array of predictions
    predictions = input_data['grid{}'.format(rep)]
    true_labels = input_data['true{}'.format(rep)]

    if args.method == 0:
      results = create_cross_entropy_grid(voting_window_size, \
        predictions, true_labels, args.threshold, args.attack)

      print(results)

    elif args.method == 1:
      results = rolling_score(voting_window_size, predictions, args.threshold)
      with open ("search_attack_attack.txt",'w') as f:
        # results = [[x,results.count(x)] for x in set(results)]
        # results.sort(key=lambda x: x[0])
        f.write(str(results))
    repeat_data.append(results)

def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(add_help=True, description=__doc__)
  parser.add_argument(
    '-size', metavar='size', dest='size', type=int,
    default=3,  # 10 works, 20 good, 30-40 max for MNIST
    help="Size of side of voting_window_size",
  )

  parser.add_argument(
    '-threshold', metavar='threshold', dest='threshold', type=float,
    default=1,  # 10 works, 20 good, 30-40 max for MNIST
    help="Threshold decision within a window",
  )

  parser.add_argument(
    '-attack', metavar='attack', dest='attack', type=float,
    default=1,  # 10 works, 20 good, 30-40 max for MNIST
    help="Attack threshold",
  )

  parser.add_argument(
    '-method', metavar='method', dest='method', type=float,
    default=0, help="Which method to use",
  )

  args = parser.parse_args()

  parse_input_file(args)

if __name__ == '__main__':
  parse_args()
  # graph_cumulative()
