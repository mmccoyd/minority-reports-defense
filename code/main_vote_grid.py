import re
from ast import literal_eval

from functools import reduce
import math

import numpy as np

# IMPORT_FILE = "../results/2017_08_24_Thu_195817_PDT.txt"
IMPORT_FILE = "../results/2017_08_24_Thu_205648_PDT.txt"
OUTPUT_FILE = IMPORT_FILE[:-4] + "_MinorityReport.txt"


#Creates the cross-entropy grid
#
#Inputs: size: size of voting window
#		predictions: 3D numpy array. 
#Returns: a 3D cross entorpy grid that preserves order of data

def create_cross_entropy_grid(size, predictions):
	#Obtain the number of elements in validation set
	num_predictions = len(predictions[0][0])

	#Create array to hold all cross-entropy values across all images
	cross_entropy_grid = []


	#Loop through all the images in validation set
	for p in range(num_predictions):
		prediction_minority_report = []

		#Obtain the p-th image
		image = predictions[..., p]

		cross_entropy_image = cross_entropy_per_image(size, image)

		cross_entropy_grid.append(cross_entropy_image)




	return cross_entropy_grid

#Returns a cross-entropy grid of the image
def cross_entropy_per_image(size, image):
	#Get number of occurences of each prediction on entire image
	unique, counts = np.unique(image, return_counts = True)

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

#Ouputs the n-th percentile cross entropy value across the max of all images
#Input: A cross entropy grid
#output: The n-th percentile
def calc_max_cross_entropy(grid):

	#Collect list of max cross_entropy per image
	max_entropies = []

	for image in grid:
		max_entropy_val = np.amax(np.array(image))
		max_entropies.append(max_entropy_val)


	return np.percentile(max_entropies, 99.99)

with open(IMPORT_FILE, 'r') as f:
	lines = f.readlines()

window_size = 0
num_repeats = 0

#Search for window size and repeats:
for line in lines:
	if "Repeats" in line:
		line = re.split('[ \n:,]', line)
		num_repeats = int(line[line.index("Repeats") + 2])
		window_size = int(line[line.index("Window") + 2])
		break

with open(OUTPUT_FILE, 'w') as f:
	count = 0
	for i in range(len(lines)):
		if "Predicted grid" in lines[i]:
			cross_entropy_grid = create_cross_entropy_grid(3, np.array(literal_eval(lines[i+1])))
			max_entropy = calc_max_cross_entropy(cross_entropy_grid)
			print(max_entropy)
			# f.write(str(false_positive_threshold))
			# f.write("count: " + str(count)  + '\n')
			# f.write(str(false_positive) + " false positive out of " + str(total) +  "\n")
			# for img in images:
			# 	f.write(str(img[0]) + " " + str(img[1]) + "\n")
			count += 1


