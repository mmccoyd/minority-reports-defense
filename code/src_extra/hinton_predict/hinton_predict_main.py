## Copyright (C) 2018, Neil Shah <neilshah430@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

import prediction
import data
import data.set_mnist_pred
import numpy as np

from data.hinton_grid_transform import execute_transform
#import attack

VALID_STORE = '../../results/pred_store'
ATTACK_STORE = '../../results/attack_store'

def execute():
 	combined_pred_grid, labels = access_predictions()
 	transformed_pred_grid = execute_transform(combined_pred_grid)
 	print(labels.shape)

def access_predictions():
	valid_store = prediction.get_store(VALID_STORE)
	valid_pred_grid = valid_store.get_pred(0, prediction.Part.valid)
        ### Fix the get_pred method; instance variables not defined
	#attack_store = attack.get_store(ATTACK_STORE)
	#attack_pred_grid = attack_store.get_pred(0, prediction.Part.valid)
	#combined_pred_grid = np.concatenate(pred_grid,attack_pred_grid,axis=0)
	labels = np.zeros(shape=(len(valid_pred_grid)))
        ### also will include number of attack images
        ### (0 --> non-attack, 1 --> attack)
	return valid_pred_grid, labels

execute()
gen_fact = data.generator.GenFactory(x_train, y_train,
                                     data.set_mnist_pred.REC_TYPE,
                                     train_ratio=self._train_ratio)
