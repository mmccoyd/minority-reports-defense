## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Easy ten class subset of Imagenet. https://github.com/fastai/imagenette"""

import client_model

NUM_LABELS = 10

class ImagenetteBase(client_model.Base):
  """Base Imagenette CNNs. Define input_shape. Children define layer logic."""
  # pylint: disable=too-few-public-methods
  input_shape = 99999 # BUG MODEL_SHAPE  # For parent constructor

  """Arguments for a training ImageDataGenerator."""
  data_gen_args = dict(width_shift_range=3,
                       height_shift_range=3,
                       horizontal_flip=True)
