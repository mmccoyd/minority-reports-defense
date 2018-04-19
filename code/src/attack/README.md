# Attack Package

Manages attack images and predictions by model grid on them.

Internally help create attack images and measures how easy that is.

Creates a 


## Attack store

Attack images are stored in one directory per experiment repetition.


# Prediction store

Predictions are stored just as they are for validation images
  and accessed using the same prediction package API,


## Attack architecture

We use the Carlini attack, by limiting its allowed pixels to the sticker.
For efficiency, we want the GPU to work on multiple images at once.
It is more efficient to fix the sticker and vary the image.


## Target Selection

Takes trained model and picks targets for images.

For images in the validation set,
gets soft max and picks one of the least likely classifications as the target.
Stores that classification in an array on disk for further use.

Input:
  dataset:
	  Name of data set to use
	  e.g.: models/models/config		
  model:
	  A model trained on the full images
	  e.g.: models/models/models0/model_all_pixels
	validation set:
	  Which images were reserved for validation set
	  e.g.: models/models/models0/data_permute		
	

Later phases can read that target selection in as a pandas array.