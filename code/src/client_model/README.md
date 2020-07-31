# Models that we defend

Package contains models adapted to our defense.
  For all models the input is [image, sparsity] and output is logit.

Adapting an existing model to our defense requires it:
 - accept a sparsity input showing which pixels do not hold valid data
 - predict well on images mising an n*n patch of pixels.

This generally means:
  - converting at least the first few Conv2D(image) to SpaConv2D([img, sparse])
  - passing the sparsity data through the SpaConv2D and other needed layers.

That conversion has been done in the models in this package.

Re-training the model to use the sparsity information is likely required.

We call these client models as we provide a defense for them,
 by wrapping them once they can handle sparse data.

There are some 'client' models in this package whose internals
  just ignore the sparse data.
Generally they are for testing or sanity checks with non-sparse data.

# Package structure

Each dataset has a sub-package defining models for it.
The package names match the dataset sames in tf.keras.datasets.

Subclass names need to be unique within a dataset, because of the config.py.

Our current imagenette models just inherit from keras.Model.
The imagenette models have changed our client_model API, below, a bit,
 and the other classes have not yet been updated from the below.

# Class structure (old)

The client_model.Base
 - initializes parent tf.keras.Model with two input layer chain from subclass
 - adds a few generic utilities

Each dataset has a package that defines INPUT_SHAPE and NUM_LABELS, 
  and a subclass, [Mnist|Fashion|Cifar10]Base, with an input_shape attribute.

Subclasses of those define
  `_create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor`
  which defines the layer chain that takes image and sparse data
  and produces a logit prediction.


# Sparse layers

To help develop sparse aware models,
  we created two layers, in client_models.sparselayers, that handle sparse data:
 - SpaConv2D
 - SpaDepthwiseConv2D

They should be drop-in replacements for their namesakes,
  though we enforce a few things for simplicity:
  - 2D
  - channels_last
  - not causal.
 