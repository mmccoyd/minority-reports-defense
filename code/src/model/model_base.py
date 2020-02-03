## Copyright (C) 2018, 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Base class for our models. Calls layer creation. Weight reinitialization."""

import os
import types

from tensorflow.keras import backend as K
from tensorflow.keras.layers import Input, Lambda
from tensorflow.keras.models import Model

import model
from lib.util.tensor import debug_call, LayerImgToStr

DEBUG = False

class OurModel(Model):
  """Saves parameters."""

  def __init__(self,
               save: bool = False, # save a config file
               store_base: str = None, # to save config file
               ):
    """Save parameters. Get layers from child. Pass input/output to parent."""
    print('{}.{}'.format(type(self).__module__, type(self).__name__))

    # Save parameters to file
    if save:
      with open(os.path.join(store_base, model._CNN_CONF), 'w') as conf_file:
        conf_file.write(f'{self.input_shape} {type(self).__name__}')

    # Inputs
    place_image = Input(shape=self.input_shape, name='Image',)
    place_sparsity = Input(shape=self.input_shape[:2] + (1,), name='Sparsity',)

    if False: #DEBUG: # print first 10 rows of first image in each batch# BUGGY
      place_image = Lambda(
        lambda p: tf.compat.v1.Print(
          p[0], [p[1]], 'CNN image rows ', first_n=300,
          summarize=10))([place_image, LayerImgToStr()(place_image)])

    # Layers
    logits = self._create(place_image, place_sparsity)

    # Model
    super().__init__(inputs=[place_image, place_sparsity], outputs=logits)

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
