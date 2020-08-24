## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

import client_model

INPUT_SIZE = 32
CHANNELS = 3
NUM_LABELS = 10

class Cifar10Base(client_model.Base):
  """Base for CIFAR10 CNNs. Defines input_shape. Children define layer logic."""
  # pylint: disable=too-few-public-methods

  def __init__(self, input_size: int = INPUT_SIZE):
    """Pass shape to parent using input_size and cifar10.CHANNELS."""
    super().__init__((input_size, input_size, CHANNELS))
    self.m_input_size = input_size

  mr_data_gen_args = dict(width_shift_range=3,
                          height_shift_range=3,
                          horizontal_flip=True)
  """Arguments for a training ImageDataGenerator."""

  def get_config(self):
    config = {'input_size': self.m_input_size}
    base_config = super().get_config()
    return dict(list(base_config.items()) + list(config.items()))
