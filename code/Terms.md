# Terms that we use

## Data

* Correct label
  The label for an image in the training or test data set.

* Original label
  For an attack image, the correct label of the image the attack is based on.

## Attack

* Attack Sticker:
  An n x n area of the image that the attacker has changed.
	They may do anything in that area, but is it small relative to image size.

* Target label:
  Label attacker wants image classified as.

## Obscured Predictions

* Obscure Area:
  Area of image we obscure before passing to model for classification. 
  It is done without any examination of the image and occurs before the CNN.
  Slightly bigger than the attack sticker, typically 1 pixel on all sides.

* Fully obscured: Models that fully obscured the sticker
* Partially obscured: Models that partially obscured the sticker
* Fully visible: Models that do not obscure the sticker, typically 3x3 grid.

* Model Grid:
  A grid of models, each of which has a fixed area if the image obscured.
	The top left model will have the top left of its input obscured.
	The next model will have the area one pixel over from that obscured.
	The models are arranged conceptually by what part of the image is obsucerd.
	Grid size is (image width/height) - obscure area size + 1
  MNIST 28*28 images with an 8x8 obscure area create a 21x21 model grid.

* Prediction (Label) Grid:
  The softmax predictions by each model in model grid,
	arranged by obsucure area location.
	Size of model grid x number of labels.

* Hinton Grid:
  Graphical representation of prediciton grids confidence.
	Plus softmax of full image model,
 	 distribution of most common prediction grid predictions.
	Based on data our method dose not have, but for reader benefit:
  * If not an attack image: the true label
	* If an attack image: the original label,
	                      the sticker fully obscured and fully visible areas.

* All Pixel Model:
  A model trained on all the pixels of the training images, none are obscured.

## Metrics

* Voting Grid:
  A small area of models that for a sticker would all have that sticker
	fully obscured.
	For that sticker location,
	they would all behave on the input as if it was not an attack.
	A basis for comparring the image presented to what we would see
	  if it was not an attack.

* Metric (grid):
  Some measure derived from Voting Grid.
	Such as cross entropy between its average softmax and that of full image models.

* Metric grid
  Grid of metrics from voting areas, ie. cross entropy grid

* Metric (image)
  A metric about the image: e.g., max cross entropy
