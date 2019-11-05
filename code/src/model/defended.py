## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Model that attacker uses. Takes image. Returns logit."""

import tensorflow as tf

from .store import ModelStore

IMAGE_SHAPE = (28, 28, 1)   # TODO FIX HACK

class DefStore(object):
  """Provides external/defended models by store_base and rep number.

  Wraps ModelStore.
  """

  def __init__(self, store_base):
    self.store = ModelStore(store_base)

  def load_model(self, rep: int = 0) -> None:
    self.store.load_model(rep)

  def get_model(self):
    model = DefModel(self.store.model)
    model.build(IMAGE_SHAPE)
    return model


class DefModel(object):
  """Take images, return logits. Provides own all_present sparsity.

  A functor, but built a bit like a model.
  """

  def __init__(self, model):
    self.model = model

  def build(self, input_shape):
    """Create spares input."""
    # Array to fake sparse, batch of one
    self.sparse_all_ones = tf.constant(tf.ones((1,) + input_shape[:2] + (1,),
                                               dtype=tf.float32))

  def __call__(self, image):
    """Return logits of image + all-present-sparse."""
    logits = self.model([image, self.sparse_all_ones])
    return logits
