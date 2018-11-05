# High level view of system data flow

## Train models and get validation set predictions

Specify dataset (MNIST|GTSRB) to dataset model and prediction packages.
   link: data, model, pred api
	 Done by main_train_models
	 Creates:  data randomization, validation prediction grid, model grid


## Create attack images
	 Creates:  attack images, attack prediction grid
	   attack images on undefended all_pixel model
     grid reports: base_id, base_correct_label, target_label, row, col, size
		               confidence on all_pixel model

## Calculate metrics


## Hinton image predictor

