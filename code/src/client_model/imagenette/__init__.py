## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Easy ten class subset of Imagenet. https://github.com/fastai/imagenette"""

import client_model

INPUT_SIZE = 224
CHANNELS = 3
NUM_LABELS = 10

class ImagenetteBase(client_model.Base):
  """Base Imagenette CNNs. Define input_shape. Children define layer logic."""
  # pylint: disable=too-few-public-methods

  """Arguments for a training ImageDataGenerator."""
  data_gen_args = dict(width_shift_range=3,
                       height_shift_range=3,
                       horizontal_flip=True)

  def __init__(self, input_size: int = INPUT_SIZE):
    """Pass shape to parent using input_size and mnist.CHANNELS."""
    super().__init__((input_size, input_size, CHANNELS))
    self.m_input_size = input_size

  def get_config(self):
    config = {'input_size': self.m_input_size}
    base_config = super().get_config()
    return dict(list(base_config.items()) + list(config.items()))
