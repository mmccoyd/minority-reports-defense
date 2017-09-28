import re
import argparse
from ast import literal_eval

from functools import reduce
import math

import numpy as np

# IMPORT_FILE = "../results/2017_08_24_Thu_195817_PDT.txt"
IMPORT_FILE = "../results/2017_09_19_Tue_094450_PDT_predictAttack.txt"
IMPORT_FILE = "../results/2017_09_18_Mon_233223_PDT_predictLog.txt"
OUTPUT_FILE = IMPORT_FILE[:-4] + "_UnanimousDecision.txt"



#Constants
METHOD_OUTPUT_DECISION = "Ouput Decision Method"
METHOD_CHECK_ATTACK = "Check for Attack Method"


CODE_NO_ATTACK = "No Attack"
CODE_MULITPLE = "Multiple Modes"
CODE_ATTACK = "Under Attack"


NO_ATTACK_CORRECT = "No Attack. Correct Prediction"
ATTACK_CORRECT = "Attack. Correct Prediction"


CODE_NO_DECISION = "No decision"
CODE_CONFLICTING_DECISION = "Conflicting decision"
CODE_WRONG_DECISION = "Wrong decision"


def create_cross_entropy_grid(size, predictions, true_labels, threshold_decision, \
     threshold_attack, methodology):
    """
    Creates the cross-entropy grid

    Inputs: size: size of voting window
        predictions: 3D numpy array. 
    Returns: a 3D cross entropy grid that preserves order of data

    """
    #Obtain the number of elements in validation set
    num_predictions = len(predictions[0][0])

    #Create dictionary to hold results
    overall_results = dict()

    if methodology == METHOD_OUTPUT_DECISION:
        #Create dictionary to hold results
    
        overall_results = {CODE_NO_DECISION: 0, \
                        CODE_CONFLICTING_DECISION: 0, CODE_WRONG_DECISION: 0, \
                        "Total": num_predictions}





    elif methodology == METHOD_CHECK_ATTACK:

        overall_results = {CODE_NO_ATTACK: 0, NO_ATTACK_CORRECT: 0, \
                        CODE_MULITPLE: 0, \
                        CODE_ATTACK: 0, ATTACK_CORRECT: 0, "Total": num_predictions}


    else:

        return None

    #Loop through all the images in validation set
    for image_num in range(num_predictions):
        
        #Obtain the i"image_num"-th image
        image = predictions[..., image_num]

        correct_label = true_labels[image_num]



        if methodology == METHOD_OUTPUT_DECISION:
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


        if methodology == METHOD_CHECK_ATTACK:
            #Search for Attack Method
            result, return_code = search_for_attack(size, image, threshold_attack,\
                                                 threshold_decision)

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
    image_decision = set()

    num_decisions = image.shape[0] * image.shape[1]

    if threshold_attack < 0:
        threshold_attack = num_decisions + threshold_attack

    else:
        threshold_attack = int(num_decisions * threshold_attack)


    if threshold_decision < 0:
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
    

def output_decision(size, image, threshold):
    """
    
    Inputs: size: size of voting window
            image: a 2D numpy array of classifications for an image
    Returns: 
    """
    image_decision = set()


    #Convert threshold to disagreeing values
    if threshold < 0:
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


def parse_input_file(args):
    """
    Parses input file
    """

    with open(IMPORT_FILE, 'r') as input_data:
        lines = input_data.readlines()

    window_size = 0
    num_repeats = 0

    voting_window_size = args.size

    #Search for window size and repeats:
    for line in lines:
        if "Repeats" in line:
            line = re.split('[ \n:,]', line)
            num_repeats = int(line[line.index("Repeats") + 2])
            window_size = int(line[line.index("Window") + 2])
            break

    


    count = 0 #Used to count repeats
    prediction_grid = None
    true_labels = None
    for i in range(len(lines)):
        # print(lines[i])

        if "Predicted grid" in lines[i]:
            prediction_grid = np.array(literal_eval(lines[i+1]))
            
        if "True labels" in lines[i]:
            true_labels = np.array(literal_eval(lines[i+1]))
            
        if true_labels is not None and prediction_grid is not None:

            if args.method == 0:

                results = create_cross_entropy_grid(voting_window_size, \
                    prediction_grid, true_labels, args.attack, args.threshold,\
                    METHOD_OUTPUT_DECISION)

            else:
                
                results = create_cross_entropy_grid(voting_window_size, \
                    prediction_grid, true_labels, args.attack, args.threshold,\
                    METHOD_CHECK_ATTACK)

            true_labels = None
            prediction_grid = None

            print(results)

            with open(OUTPUT_FILE, 'a') as output_file:
                if args.method == 0:
                    output_file.write(METHOD_OUTPUT_DECISION)
                else:
                    output_file.write(METHOD_CHECK_ATTACK)


                output_file.write("Decision threshold" + str(args.threshold) + "\n")
                if args.method == 1:
                    output_file.write("Attack threshold" + str(args.attack) + "\n")
                output_file.write(str(results))




def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(add_help=True, description=__doc__)
  parser.add_argument(
    '-size', metavar='size', dest='size', type=int,
    default=3,  # 10 works, 20 good, 30-40 max for MNIST
    help="Number of training steps.",
  )

  parser.add_argument(
    '-threshold', metavar='threshold', dest='threshold', type=float,
    default=1,  # 10 works, 20 good, 30-40 max for MNIST
    help="Number of training steps.",
  )

  parser.add_argument(
    '-attack', metavar='attack', dest='attack', type=float,
    default=1,  # 10 works, 20 good, 30-40 max for MNIST
    help="Number of training steps.",
  )
  parser.add_argument(
    '-method', metavar='method', dest='method', type=float,
    required=True,  # 10 works, 20 good, 30-40 max for MNIST
    help="Number of training steps.",
  )
  args = parser.parse_args()

  parse_input_file(args)

if __name__ == '__main__':
  parse_args()