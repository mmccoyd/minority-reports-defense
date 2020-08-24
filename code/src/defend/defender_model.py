## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Model: Defend a wrapped client model."""

import tensorflow as tf

import defend.lib.mask_ones as mask_ones
from defend.lib.functions import OccludeGridPredictor

DEBUG = True

class DefenderModel(tf.keras.Model):
  """Wraps a client model, does all-pixel and grid predictions."""
  # missing get_config as model as arg
  # pylint: disable=abstract-method, too-many-ancestors

  def __init__(self,
               inner_model: tf.keras.Model,
               occlude_sz: int,
               stride: int):
    """Create inner model and needed predictiors.

    inner_model: trained model [image, sparse] -> logit for label classes
    occlude_sz: might differ from how inner model was trained
    """
    super().__init__(name='MinorityReport')

    # Save args
    self.inner_model = inner_model
    self.image_shape = inner_model.layers[0].input_shape[0][1:]#[row, col, chan]
    self.occlude_sz = occlude_sz
    self.stride = stride

    # Mask for all pixel
    self.mask_ones = mask_ones.MaskOnes(self.image_shape[:2]) # [row, col]

    self.occlude_predictor = None

  def build(self, input_shape): # input_shape is `[None, rows, cols, chans]`
    inner_input = [input_shape, # image
                   input_shape[:-1] + (1,)] # mask

    # Occlude predictor
    num_labels = self.inner_model.compute_output_shape(inner_input)[-1]
    self.occlude_predictor = OccludeGridPredictor(self.inner_model,
                                                  self.image_shape,
                                                  self.occlude_sz,
                                                  self.stride,
                                                  num_labels)

  @tf.function
  def call(self, inputs, training=None, mask=None):
    image = inputs

    # Get logits
    if training:
      # FAKE not use. TODO: feed random sparse in
      logit_allpix = self.inner_model([image, self.mask_ones(image)])
    else:
      # Create all pixel prediction, using mask of all ones
      logit_allpix = self.inner_model([image, self.mask_ones(image)])

    out_ten = tf.dtypes.cast(tf.nn.softmax(logit_allpix), tf.float16)
    # TODO incorporate grid

    # TODO: training -> [softmax, None]
    #       eval -> [softmax, anomoly]
    return out_ten

  # def fit - use parent

  # def load_weights TODO

  @tf.function
  def predict_grid_on_batch(self, batch):
    """Create occluded prediction grid."""
    return self.occlude_predictor.predict_batch(batch)
