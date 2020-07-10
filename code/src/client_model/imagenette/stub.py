## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Stub model to test dataset throughput."""

from tensorflow.keras import layers, models, optimizers

from client_model import SpaConv2D
from client_model.imagenette import INPUT_SHAPE, NUM_LABELS

DEBUG = False

class Stub(models.Model):
  """[image, sparsity] -> logit."""

  """Arguments for a training ImageDataGenerator."""
  data_gen_args = dict(rotation_range=1,
                       zoom_range=0.1,
                       width_shift_range=0.1,
                       height_shift_range=0.1) # Good for Fashion and MNIST

  def suggested_optimizer(_self, batches_per_epoch):
    """Suggested optimizer is Adom w/ exp. decay 1e-3, 0.95, once per epoch."""
    return optimizers.Adam(
      learning_rate=optimizers.schedules.ExponentialDecay(
        1e-3, batches_per_epoch, 0.95))

  def __init__(self):

    place_image = layers.Input(shape=INPUT_SHAPE, name='Image',)
    place_sparsity = layers.Input(shape=INPUT_SHAPE[:2] + (1,),
                                  name='Sparsity',)
    f_ten, s_ten = place_image, place_sparsity

    # Simple conv layers, each producing one feature map
    for lay in range(3):
      f_ten, s_ten = SpaConv2D(
        1, (3, 3), strides=(3, 3),
        name=f'Conv-{lay}')([f_ten, s_ten])

    # Dense to logit
    f_ten = layers.AveragePooling2D()(f_ten)
    f_ten = layers.Flatten()(f_ten)
    logits = layers.Dense(NUM_LABELS)(f_ten)

    super().__init__(inputs=[place_image, place_sparsity], outputs=logits)

  def load_pre(self):
    """Does nothing."""
    pass

  def set_conv_trainable(self, trainable: bool):
    """Does nothing."""
    pass
