## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

import model.model_base

INPUT_SHAPE = (32, 32, 3)
NUM_LABELS = 10

class Cifar10Base(model.model_base.OurModel):
  """Base for CIFAR10 CNNs. Defines input_shape. Children define layer logic."""
  # pylint: disable=too-few-public-methods
  input_shape = INPUT_SHAPE  # For parent constructor
