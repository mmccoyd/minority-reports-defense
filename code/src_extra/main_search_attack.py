## main_search_attack.py -- 
##
## Copyright (C) 2017, Won Park <wonpark@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.
"""
Version 3

This file calculates the metric "Search Attack" using a method called Ouput Decision
Under this methdology, some threshold value is set.
Then, the voting grid is checked to see how many decisions can be output through voting windows.
If there are multiple conflicting decisions, the image is believed to be under attack
"""

import re
import argparse
from ast import literal_eval

from functools import reduce
import math

import numpy as np


# IMPORT_FILE = "./grids_20171001_113019_tr20000_rep3_ep30.npz"
IMPORT_FILE = "./attacks_20171018_144544_grids_20171018_145946_doall.npz"
OUTPUT_FILE = IMPORT_FILE[:-4] + "_UnanimousDecision.txt"


METHOD_OUTPUT_DECISION = "Ouput Decision Method"


CODE_NO_ATTACK = "No Attack"
CODE_MULITPLE = "Multiple Modes"
CODE_ATTACK = "Under Attack"


NO_ATTACK_CORRECT = "No Attack. Correct Prediction"
ATTACK_CORRECT = "Attack. Correct Prediction"


CODE_NO_DECISION = "No decision"
CODE_CONFLICTING_DECISION = "Conflicting decision"
CODE_WRONG_DECISION = "Wrong decision"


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
    num_predictions = len(predictions[0][0])

    #Create dictionary to hold results
    overall_results = dict()

    #Create dictionary to hold results

    overall_results = {CODE_NO_DECISION: 0, \
                    CODE_CONFLICTING_DECISION: 0, CODE_WRONG_DECISION: 0, \
                    "Total": num_predictions}


    #Loop through all the images in validation set
    for image_num in range(num_predictions):
        
        #Obtain the i"image_num"-th image
        image = predictions[..., image_num]

        correct_label = true_labels[image_num]


        #Output Decision Method
        image_decision = output_decision(size, image, threshold_decision)

        if len(image_decision) == 0:
            overall_results[CODE_NO_DECISION] += 1
            continue
        elif len(image_decision) > 1:
            overall_results[CODE_CONFLICTING_DECISION] += 1
            continue

        elif image_decision.pop() != true_labels[image_num]:
            overall_results[CODE_WRONG_DECISION] += 1

    return overall_results

    

def output_decision(size, image, threshold):
    """
    Method that outputs decision.
    Checks to see if there exists any voting grids with majority element meeting some threshod.
    Size is determined by input.  
    Inputs: size: size of voting grid
            image: a 2D numpy array of classifications for an image
    Returns: A set of all majority elements found. 
    """
    image_decision = set()


    #Convert threshold to disagreeing values
    if threshold <= 0:
        disagreeing_values = abs(threshold)
    else:
        disagreeing_values = size * size * (1 - threshold)
    

    #Loop through all the pixels
    for x in range(len(image) - size + 1):
        for y in range(len(image[0]) - size + 1):
            
        
            voting_window_results= dict()

            for i in range(size):
                for j in range(size):
                    val = image[x + i][y + j]

                    if val not in voting_window_results:
                        voting_window_results[val] = 0
                    voting_window_results[val] += 1

            #Check threshold is met
            majority_decision = max(voting_window_results, key=voting_window_results.get)
            count = voting_window_results[majority_decision]

            if size * size - count <= disagreeing_values:

                image_decision.add(majority_decision)

    return image_decision


def rolling_score(size, predictions, max_threshold = 9):
  """
  Returns an array for every threshold value, how many images were recorded as "No Attack"

  Inputs: size: size of voting window
    predictions: numpy array of image predictions. 
  Returns: 
    An array of length equal to the number of predictions.
    Each element in the array is equal to the score. 
  """

  #Obtain the number of elements in validation set
  num_predictions = len(predictions)

  final_score = []
  print("Image size: " + str(num_predictions))

  for threshold in range(0, max_threshold):
  #Loop through all the images in validation set
    print(threshold)

    count = 0 

    for image_num in range(num_predictions):

      #Obtain the "image_num"-th image
      image = np.argmax(predictions[image_num], 2)

      result = output_decision(size, image, -1 * threshold)
      if len(result) == 1:  #No Attack
        count += 1

    final_score.append(float(count / num_predictions))

  return final_score



def rolling_score_single_image(size, image, max_threshold = 9):
  """
  Calculates the "score" of every prediction.
  The score is the lowest threshold at which the image is predicted to be an attack

  Note: 
  The higher the threhold, the more likely it is that an image will be outputted as an attack

  Inputs: 
    size: size of voting window
    image: numpy array of single image prediction
  Returns: 
    An array of length equal to the number of predictions.
    Each element in the array is equal to the score. 
  """

  
  for threshold in range(0, max_threshold + 1):
    
    result = output_decision(size, image, -1 * threshold)
    if len(result) > 1: 
      return threshold

  return max_threshold + 1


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
      with open ("unanimous_vote_attack.txt",'w') as f:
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
    '-method', metavar='method', dest='method', type=float,
    default=0, help="Which method to use",
  )

  args = parser.parse_args()

  parse_input_file(args)

if __name__ == '__main__':
  parse_args()