## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Model that defends a wrapped client model."""

import tensorflow as tf
from tensorflow.keras.layers import Input

import lib.layer.mask.mask_ones
from model.functions import AllPixelPredictor, OccludeGridPredictor

DEBUG = True

class OurModel(tf.keras.Model):
  """Wraps a client model, does all-pixel and grid predictions."""

  def __init__(self, inner_model: tf.keras.Model, occlude_sz: int):
    """Create inner model and needed predictiors.

    inner_model: trained model [image, sparse] -> logit for label classes
    occlude_sz: might differ from how inner model was trained
    """
    # Image shape from client model
    image_shape = inner_model.layers[0].input_shape[0][1:] # [_, _, _]

    # Input image placeholder
    place_image = Input(shape=image_shape, name='Image',)

    # All Pixel: Wrap client model
    mask_ones = lib.layer.mask.mask_ones.MaskOnes(image_shape[:2])
    logit_allpix = inner_model([place_image, mask_ones(place_image)])

    inner_labels = logit_allpix.shape[-1]

    out_ten = tf.dtypes.cast(tf.nn.softmax(logit_allpix), tf.float16)

    if DEBUG:
      print(f'Out ten: {out_ten},  inner_labels: {inner_labels}', flush=True)

    # Parent init
    super().__init__(inputs=place_image, outputs=out_ten)

    # Properties
    self.inner_model = inner_model
    self.occlude_predictor = OccludeGridPredictor(inner_model, image_shape,
                                                  occlude_sz, inner_labels)


  # def fit - use parent

  # def load_weights TODO

  @tf.function
  def predict_all_on_batch(self, x):
    """Predict all-pixel prediction."""
    return self.predict_on_batch(x)

  @tf.function
  def predict_grid_on_batch(self, x):
    """Create occluded prediction grid."""
    return self.occlude_predictor.predict_batch(x)
