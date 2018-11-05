# Notes on Sparcity Invariant CNNs

https://arxiv.org/pdf/1708.06500.pdf


# Our implementation plan

Generator: creates with 1's or with obscured region and sparsity mask.
 -> image
 -> sparse meta: corner and size

Obscure Layer:
 -> sparse
 -> image * sparse



Train:
Image ->
         corner -


When we evaluate if an image is an attack,
  we first determine its classification for
	- the full image with all pixels visible
	- each possible location of an obscure area larger than the attack patch

To do this, we train two models.
The first is trained with images where all pixels always have data.
The second is trained with images where a square area is obscured
  and an accompanying sparsity mask indicates the obscured area.
The obcured area is randomized in training to use all possible locations.

The sparsity mask is feed to a sparsity invariant convolutional layers (ref),
  which keeps the activation normalized despite varying data sparsity
	within the receptive field.

We measure the normal image accuracy of our models
  as a benchmark of the modest underlying accuracy of our models,
	and as a check that the obscured model provides sufficient performance
	for all obscured locations.
Our all pixel model has accuracy of XX on MNIST for validation images.
Our obscured model has accuracy ranging from XX to XX
  depending on the obscured area location.





As an implementation detail, we initially had trained a separate model
  for each obcured area location
  but no longer find that neccessary for these data sets.




# https://github.com/PeterTor  unrelated to authors

Implementation of sparse convolution layer as function not layer:
https://github.com/PeterTor/sparse_convolution/blob/master/sparse.py

