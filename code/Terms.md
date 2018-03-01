# Terms that we use

* Correct label
  The label for an image in the training or test data set.

* Original label
  For an attack image, the true label of the image the attack is based on.

* Attack Sticker:
  An n x n area of the image that the attacker has changed.

* Obscure Area:
  We obscure parts of the image.
  It is done without any examination of the image and occurs before the CNN.
  Slightly bigger than the attack sticker.

* All Pixel Model:
  A model trained on all the pixels of the training images, none are obscured.

* Model Grid:
  Models trained on images that have part of their input obscured.
	One model will have the top left of its input obscured.
	Another model will have the area one pixel over from that obscured.
	The models are arranged conceptually by what part of the image is obsucerd.
	Grid size is (image width/height) - obscure area size + 1

* Fully obscured
* Partially obscured
* Fully visible

* Prediction (Label) Grid:
  The softmax predictions by each model in model grid,
	arranged by obsucure area location.

* Hinton Grid:
  Graphical representation of prediciton grids confidence.
	Plus softmax of full image model,
 	 distribution of most common prediction grid predictions.
	Based on data our method dose not have, but for reader benefit:
  * If not an attack image: the true label
	* If an attack image: the original label,
	                      the sticker fully obscured and fully visible areas.
	

* Voting Grid:
  A small area of models that for a sticker would all have that sticker
	fully obscured.
	For that sticker location,
	they would all behave on the input as if it was not an attack.
	A basis for comparring the image presented to what we would see if it was not an attack.

* Metric (grid):
  Some measure derived from Voting Grid.
	Such as cross entropy between its average softmax and that of full image models.

* Metric grid
  Grid of metrics from voting areas, ie. cross entropy grid

* Metric (image)
  A metric about the image: e.g., max cross entropy
