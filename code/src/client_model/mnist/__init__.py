## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

import client_model

INPUT_SIZE = 28
CHANNELS = 1
NUM_LABELS = 10

class MnistBase(client_model.Base):
  """Base for MNIST CNNs. Defines input_shape. Children define layer logic."""
  # pylint: disable=too-few-public-methods

  def __init__(self, input_size: int = INPUT_SIZE):
    """Uses input_size and mnist.CHANNELS to pass shape to parent."""
    super().__init__((input_size, input_size, CHANNELS))
