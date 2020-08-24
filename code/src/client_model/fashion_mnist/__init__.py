## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Models for the Fashion MNIST dataset."""

import client_model

INPUT_SIZE = 28
CHANNELS = 1
NUM_LABELS = 10

class FashionBase(client_model.Base):
  """Base for Fashion CNNs. Defines input_shape. Children define layer logic."""
  # pylint: disable=too-many-ancestors, too-few-public-methods

  def __init__(self, input_size: int = INPUT_SIZE):
    """Pass shape to parent using input_size and fashion_mnist.CHANNELS."""
    super().__init__((input_size, input_size, CHANNELS))
    self.m_input_size = input_size

  def get_config(self):
    config = {'input_size': self.m_input_size}
    base_config = super().get_config()
    return dict(list(base_config.items()) + list(config.items()))
