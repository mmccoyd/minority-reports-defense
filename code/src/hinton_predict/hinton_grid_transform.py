## hinton_grid_transform.py - transforms Hinton prediction grid into new grid
## more effective for the CNN
## Copyright (C) 2018, Neil Shah <neilshah430@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

import numpy as np

# def load_grids(file_path):
#     """Takes in a string file_path to a .npz file containing a Hinton 
# 		prediction grid, as well as the full_NN prediction, as well as 
# 		true labels. Returns Hinton prediction grid, full NN prediction,
# 		and true labels.
# 	"""
#     grids = np.load(file_path)
#     return grids['grid0'], grids['full_net0'], grids['true0']

def get_argmaxes(pred_grid):
	"""Returns a dictionary for one image containing argmax indices as keys
	   and counts of models that had those indices as their argmaxes as values
	   for a single image.
	"""
	#pred_grids is a 21 x 21 x 10 array of softmaxes
	dict_maxes = {}
	for model_row in pred_grid:
		for model in model_row:
			max = np.argmax(model)
			dict_maxes[max] = dict_maxes.get(max, 0) + 1
	return dict_maxes

def create_index_array(list_dict_maxes, max_argmaxes, entire_grid):
	"""Creates and returns a list of index arrays, one for each image of
	   entire_grid. Uses option 3A for creating the index_array where, for each image,
	   the argmax indices are computed and stored. If for any image, there is
	   number of argmaxes less than max_argmaxes, the summing procedure is used where the
	   unused indices are summed over for all the models and the indices with highest sums
	   are included in the index array until max_argmaxes reached.
	"""
	#Creates an index array with max_argmaxes length for all the images
    #entire_grid is for example 68x21x21x10 array
    #Option 3a --> argmaxes, then sums for remainder of indices
	list_index_arrays = []
	for i in range(len(entire_grid)):
		argmax_dict = list_dict_maxes[i]
		items = list(argmax_dict.items())
		max_indices = argmax_dict.keys()
		unused_indices = [i for i in range(10) if i not in max_indices]
		spec_image = entire_grid[i]
		index_array = []
		while items:
			max_argmax_tuple = max(items, key=lambda x: x[1])
			index_array.append(max_argmax_tuple[0])
			items.remove(max_argmax_tuple)
		if len(index_array) < max_argmaxes:
			unused_dict = {}
			for row in spec_image:
				for col in row:
					for ind in unused_indices:
						unused_dict[ind] = unused_dict.get(ind, 0) + col[ind]
			#Adds max_argmaxes - len(index_array) indices based on max of sums for unused indices
			while len(index_array) < max_argmaxes:
				unused_items = list(unused_dict.items())
				max_unused_argmax_tuple = max(unused_items, key=lambda x: x[1])
				index_array.append(max_unused_argmax_tuple[0])
				unused_items.remove(max_unused_argmax_tuple)
		list_index_arrays.append(index_array)
	return list_index_arrays

def recreate_prediction_grid(orig_pred_grid, index_arrays, max_argmaxes, extend_amount):
	"""Constructs a new prediction grid using the index arrays and option 3A. Also, this
	   method included the padding procedure, where all 4 sides of the matrix are padded by
	   extend_amount to get a 25x25xmax_argmaxes set of transformed predictions for each image.
	"""
	#max_argmaxes is length of each index_array
	#Shape of new prediction grid = (num_images, num_models + 2*extend_amount, num_models + 2*extend_amount, max_argmaxes)
	#Fill in inner part of trans_grid first, then worry about padding borders to reduce complexity
	original_shape = list(orig_pred_grid.shape)
	original_shape = list(orig_pred_grid.shape)
	trans_grid = np.zeros(shape=(original_shape[0], original_shape[1] + 2*extend_amount, 
		original_shape[2] + 2*extend_amount, max_argmaxes))
	for i in range(len(orig_pred_grid)):
		image = orig_pred_grid[i]
		ind_arr = index_arrays[i]
		for row_ind in range(0, len(trans_grid[i])):
			for col_ind in range(0, len(trans_grid[i])):
				if row_ind < extend_amount and col_ind < extend_amount:
					new_vals = (image[0][0])[ind_arr]
					trans_grid[i][row_ind][col_ind] = new_vals
				elif row_ind < extend_amount and col_ind >= extend_amount and col_ind < (len(trans_grid[i]) - extend_amount):
					new_vals = (image[0][col_ind - extend_amount])[ind_arr]
					trans_grid[i][row_ind][col_ind] = new_vals
				elif row_ind < extend_amount and col_ind >= (len(trans_grid[i]) - extend_amount):
					new_vals = (image[0][len(image)-1])[ind_arr]
					trans_grid[i][row_ind][col_ind] = new_vals
				elif row_ind >= extend_amount and row_ind < (len(trans_grid[i]) - extend_amount) and col_ind < extend_amount:
					new_vals = (image[row_ind - extend_amount][0])[ind_arr]
					trans_grid[i][row_ind][col_ind] = new_vals
				elif row_ind >= extend_amount and row_ind < (len(trans_grid[i]) - extend_amount) and col_ind >= (len(trans_grid[i]) - extend_amount):
					new_vals = (image[row_ind - extend_amount][len(image) - 1])[ind_arr]
					trans_grid[i][row_ind][col_ind] = new_vals
				elif row_ind >= (len(trans_grid[i]) - extend_amount) and col_ind < extend_amount:
					new_vals = (image[len(image) - 1][0])[ind_arr]
					trans_grid[i][row_ind][col_ind] = new_vals
				elif row_ind >= (len(trans_grid[i]) - extend_amount) and col_ind >= extend_amount and col_ind < (len(trans_grid[i]) - extend_amount):
					new_vals = (image[len(image) - 1][col_ind - extend_amount])[ind_arr]
					trans_grid[i][row_ind][col_ind] = new_vals
				elif row_ind >= (len(trans_grid[i]) - extend_amount) and col_ind >= (len(trans_grid[i]) - extend_amount):
					new_vals = (image[len(image) - 1][len(image) - 1])[ind_arr]
					trans_grid[i][row_ind][col_ind] = new_vals
				else:
					new_vals = (image[row_ind - extend_amount][col_ind - extend_amount])[ind_arr]
					trans_grid[i][row_ind][col_ind] = new_vals
	return trans_grid


def execute_transform(entire_grid, extend_amount=2):
	"""Executes the transformation of the Hinton prediction grids and returns a new, transformed
	   prediction grid of size num_images x (21 + extend_amount) x (21 + extend_amount) x max_argmaxes
	"""
	list_dict_maxes = []
	for image in entire_grid:
		list_dict_maxes.append(get_argmaxes(image))
	max_argmaxes = max([len(dictionary) for dictionary in list_dict_maxes]) #gets the max number of argmaxes among all images
	index_arrays = create_index_array(list_dict_maxes, max_argmaxes, entire_grid)
	return recreate_prediction_grid(entire_grid, index_arrays, max_argmaxes, extend_amount)
# a = execute_transform(load_grids("../attacks_20171006_115153_obs6_full_grids_20171009_173631_doall.npz")[0])
