## Copyright (C) 2018, 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Base class for our models. Calls layer creation. Weight reinitialization."""

from typing import Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras import backend as K

@tf.function
def expected_data_preprocess(image: np.ndarray, label):
  """From [0 255] RGB to mean 0 variance 1. tf.image.per_image_standardization
  """
  return tf.image.per_image_standardization(image), label

class Base(models.Model):
  """Base class of client models we defend. [image, sparsity] -> logit."""
  # pylint: disable=too-many-ancestors

  @classmethod
  def mr_expected_data_preprocess(cls):
    """Function producing expected image format: [-1, 1], mean 0 var 1, ....

    Function: (image: np.ndarray: uint, int) ->  (image: np.ndarray, label: int)
    """
    return expected_data_preprocess

  data_gen_args = dict(rotation_range=1,
                       zoom_range=0.1,
                       width_shift_range=0.1,
                       height_shift_range=0.1) # Good for Fashion and MNIST
  """Arguments for a training ImageDataGenerator."""

  @classmethod
  def mr_suggested_optimizer(cls, batches_per_epoch):
    """Adam w/ exp. decay 1e-3, 0.95, once per epoch."""
    return optimizers.Adam(
      learning_rate=optimizers.schedules.ExponentialDecay(
        1e-3, batches_per_epoch, 0.95))

  def __init__(self, input_shape: Tuple[int, int, int]):
    """Get layers from child. Pass input/output to parent.

    Arg: input_shape: shape of image, some datasets or preproccesing may vary.
    """
    print(f'{type(self).__module__}.{type(self).__name__}: input:{input_shape}')

    # Inputs
    place_image = layers.Input(shape=input_shape, name='input_image',)
    place_sparsity = layers.Input(shape=input_shape[:2] + (1,),
                           name='input_sparse',)

    #if DEBUG: # print first 10 rows of first image in each batch# BUGGY
    #  place_image = layers.Lambda(
    #    lambda p: tf.compat.v1.Print(
    #      p[0], [p[1]], 'CNN image rows ', first_n=300,
    #      summarize=10))([place_image, LayerImgToStr()(place_image)])

    # Logit from image and sparsity
    # pylint: disable=no-member  # children have _create
    logits = self._create(place_image, place_sparsity)

    # Model
    super().__init__(inputs=[place_image, place_sparsity], outputs=logits)

  def mr_reset_weights(self):
    """Reinitialize the model weights, to a set of new initial values.

    Taken from: www.codementor.io/
      nitinsurya/how-to-re-initialize-keras-model-weights-et41zre2g

    Apparently this may not work for recurent layers, but we have none.
      https://github.com/keras-team/keras/issues/609
    """
    session = K.get_session()
    for layer in self.layers:
      if hasattr(layer, 'kernel_initializer'):
        layer.kernel.initializer.run(session=session)

  def mr_set_convs_trainable(self, level: int = 2):
    """Which conv's are trainable. 0-none, 1-top most, 2-all.

    May not have any effect on some models.
    """
    del level

  def call(self, inputs, *args, **kwargs):
    """Debug wrap of call so we can log its I/O shapes."""
    return super().call(inputs, *args, **kwargs)
