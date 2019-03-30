## Copyright (C) 2018, 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Base class for our models, provides inital weight reinitialization method.
"""

import types

from tensorflow.keras import backend as K
from tensorflow.keras.models import Model

from util.tensor import debug_call

DEBUG = True

def predict(self, data_in): # returns a function. returning a tensor...
  """Wrap model self(). Creating predictor function on that tensor data."""
  return self(data_in)  # needed for carlini attack
# TODO just write as class method

class OurModel(Model):
  """Has util to re-init weights to a new initial set of values, and call_log"""

  def __init__(self, inputs=None,  outputs=None): # I/O for parent
    """Add Carnini needed properties. Pass args to parent."""
    # Add Carlini properties needed  (in addition to num_labels)
    self.image_size = self.image_shape[0]
    self.num_channels = self.image_shape[-1]
    # Add Carlini predict neeeded
    self.predict = types.MethodType(predict, self)

    super().__init__(inputs=inputs, outputs=outputs)

  def reset_weights(self):
    """Reinitialize the model weights, to a set of new initial values.

    Taken from: www.codementor.io/
      nitinsurya/how-to-re-initialize-keras-model-weights-et41zre2g

    Apparently this may not work for recurent layers, but we have none.
      https://github.com/keras-team/keras/issues/609
    """
    session = K.get_session()
    for layer in self.layers:
        if hasattr(layer, 'kernel_initializer'):
            layer.kernel.initializer.run(session=session)

  @debug_call(DEBUG)
  def call(self, inputs, *args, **kwargs):
    """Debug wrap of call so we can log its I/O shapes."""
    return super(OurModel, self).call(inputs, *args, **kwargs)

###
# Internal

_CNN_CONF = 'model_cnn.conf'
"""Under models dir: cnn config file."""
