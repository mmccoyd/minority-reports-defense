# Models that we defend

The models we've adapted to our defense live here.

They've been adapted to take an image and a sparsity mask as input.

Adapting an existing model to our defense requires it:
 - accept a sparsity input
 - predict on sparse image data reasonably well.

This generally means converting at least the first few Conv2D layers
  into SpaConv2D
	and passing the sparsity data through the SpaConv2D and any pooling layers.
That is the conversion that has been done in the models in this package tree.

Training the model weights to use that sparsity information is likely required.

# Class structure

The client_model.Base
 - initializes parent tf.keras.Model with two input layer chain from subclass
 - adds a few generic utilities

Each dataset has a package that defines INPUT_SHAPE and NUM_LABELS, 
  and a subclass, [Mnist|Fashion|Cifar10]Base, with an input_shape attribute.
The package names match the dataset sames in tf.keras.datasets.

Subclasses of those define
  `_create(self, f_ten: tf.Tensor, s_ten: tf.Tensor) -> tf.Tensor`
  which defines the layer chain that takes image and sparse data
  and produces a logit prediction.

Subclass names need to be unique within a dataset, because of the config.py.

# SpaConv2D

It is much easier to handle sparse input with this replacment of Conv2D.