# Architecture

This describes how the separate phases of the system connect.

The main phases are
* get data
* train models
* make prediction grid
* compute metrics
* train forest
* run forest

To simplify, each is in a package that hides its details.
Several are expensive to run, particularly models, so most store their data.
We run a few repetitions of each experiment, like three, to ensure we were not just lucky.
We would like all that abstracted away inside the packages and just give a clean api.

Maybe:
```
../../results/store_base/

  # Model and data stores stay together as model is expensive and rely on data.
	# Create each time (for safety). Symlink to default name.
  model_store ->     also maybe	(data_store ->)
	model_dataset_date_args/
    dataset.conf
    dataset[0..n]

    model.config
		model_cnn.config
    models/model[0..n]
		   log_troin.txt
			 model_all_pixel
			 model_grid_ig_tl_row_col
		
  	# Prediction is straight application of model to train and validation data.
	  # We do all_pixel for all images, but grid just for the validation images.
		# and they are cheap, so not worry about overwriting 
	  pred[0..n]]/
		  all_pixel_softmax [train, validate, test]
  	  grid_softmax       [validate, test]

  

  attacks/attacks[0..n]/
	  metadata
	  img_id_tgt_row_col_conftgt [validate, test


	att_pred
	  all_pixels_softmax [
	  grid_softmax
```


So,
* When using a pagkage, tell it a data store 'name', which is really a path on disk.
* It uses that name to store or retrieve data.
* The storage details for are package are its problem.
	* But likely text files or npz files.
	* Repetitons are likey separated in directories by repeat numbers, or with <rep#> added to file name.
* Modules are given the date they need as typically numpy arrays.
	* They do not need to know the storage names used to get that data.
	* This simplifies things and allows some separation of stores, if desired.
* Modeles often store their results. To disk, but that is a detail they manage.
* Modeles that store results can later retrieve them given the storage name and repetition number.
* Modeles likely return the results as numpy arrays.
* Modeles might keep log files of the work they did.
	* The logs are useful for us. But if they are not central to later phases,
	   they just go on disk with no access API.

Main programs use modules to create results.
Mains that need data from prior phases import that module, tell it the store desired, and rep,
  and use simple API to get data.
Data is returned syncronized by the permutation for that rep that is retrieeved from the data module.
So, if data and predict are given the same store name,
  then the prediction returned match the permutation returned from data.



## Data
We train and test three times, each is an experiment repeticon.

MNIST has train and test sets. 

Each repetion randomly splits the train data into train and validation.

Models are trained on train data.
  they are validated on that as comparison reporting on the general accuracy.
	
Adversarial examples are created on  
