## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Base class for our models to restore initial small random weights in training.

Better would be to reinitialize to small random weights.
But that would be common functionality as well, so the base class is helpful.
"""

import os
from keras.models import Model

from util.tensor import debug_call

INITIAL_WEIGHTS = 'initial_weights_model.h5'
"""Name of initial weights stored for restore for next experiment."""

DEBUG = True

class OurModel(Model):
  """Provide initial weight store and restore ability."""

  def __init__(self,
               initial_weights_dir: str, # for saving weights
               inputs=None,  # For parent
               outputs=None):# For parent

    """Remember restore path."""
    self.initial_weights_file = os.path.join(initial_weights_dir,
                                             INITIAL_WEIGHTS)
    # Init parent
    super().__init__(inputs=inputs, outputs=outputs)

  def save_initialweights(self) -> None:
    """Save initial weights to disk."""
    self.save_weights(self.initial_weights_file)

  def restore_initialweights(self) -> None:
    """Restore initial weights from disk."""
    self.load_weights(self.initial_weights_file)

  def cleanup(self) -> None:
    """Remove initial weights from disk as cleanup."""
    os.remove(self.initial_weights_file)

  @debug_call(DEBUG)
  def call(self, inputs, *args, **kwargs):
    """Debug wrap of call so we can log its I/O shapes."""
    return super(OurModel, self).call(inputs, *args, **kwargs)

###
# Internal

_CNN_CONF = 'model_cnn.conf'
"""Under models dir: cnn config file."""
