## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Model that defends a wrapped client model."""

import tensorflow.keras

from model.functions import AllPixelPredictor, OccludeGridPredictor

DEBUG = True

class OurModel(tensorflow.keras.Model):
  """Wraps a client model, does all-pixel and grid predictions."""

  def __init__(self, inner_model: tensorflow.keras.Model, occlude_sz: int):
    """Create inner model and needed predictiors.

    inner_model: trained model [image, sparse] -> softmax for label classes
    occlude_sz: might differ from how inner model was trained
    """
    # Input tensors and image shape
    image = inner_model.layers[0].input
    image_shape = inner_model.layers[0].input_shape[0][1:]
    sparse = inner_model.layers[1].input
    if DEBUG:
      print(f'Image: {image},  shape: {image_shape},  sparse: {sparse}')

    # Output tensor
    out_ten = inner_model([image, sparse])
    inner_labels = out_ten.shape[-1]
    if DEBUG:
      print(f'Out ten: {out_ten},  inner_labels: {inner_labels}', flush=True)

    # Parent init
    super().__init__(inputs=[image, sparse], outputs=out_ten)

    # Properties
    self.inner_model = inner_model
    self.all_pix_predictor = AllPixelPredictor(inner_model, image_shape)
    self.occlude_predictor = OccludeGridPredictor(inner_model, image_shape,
                                                  occlude_sz, inner_labels)


  # def fit - use parent

  # def load_weights TODO

  def predict_all_on_batch(self, x):
    """Predict all-pixel prediction."""
    return self.all_pix_predictor.predict_batch(x)

  def predict_grid_on_batch(self, x):
    """Create occluded prediction grid."""
    return self.occlude_predictor.predict_batch(x)
