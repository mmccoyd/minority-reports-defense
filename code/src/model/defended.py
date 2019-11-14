## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Model that attacker uses. Takes image. Returns logit."""

import tensorflow as tf

from lib.functions.functions import OccludeGridPredictor
from .store import ModelStore

IMAGE_SHAPE = (28, 28, 1)   # TODO FIX HACK
LABELS = 10

class DefStore(object):
  """Provides external/defended models by store_base and rep number.

  Wraps ModelStore.
  """

  def __init__(self, cfg):
    self.cfg = cfg
    self.store = ModelStore(store_base = cfg.model_savedir_lnk)


  def load_model(self, rep: int = 0) -> None:
    self.store.load_model(rep)

  def get_model(self):
    model = DefModel(self.cfg, self.store.model)
    model.build(IMAGE_SHAPE)
    return model


class DefModel(object):
  """Take images, return logits. Provides own all_present sparsity.

  A functor, but built a bit like a model.
  """

  def __init__(self, cfg, model):
    self.cfg = cfg
    self.model = model
    self.window = 3

  def build(self, input_shape):
    """Create spares input."""
    # Array to fake sparse, batch of one
    self.sparse_all_ones = tf.constant(tf.ones((1,) + input_shape[:2] + (1,),
                                               dtype=tf.float32))
    self.predictor = OccludeGridPredictor(self.model, input_shape,
                                          self.cfg.def_occlude, LABELS)


  def __call__(self, image):
    """Return logits of images + all-present-sparse.

    for each nxn (3x3) window:
    - find most common
    - filter those out those specific logits
    - find highest of those remaining (might be a predicted or a < highest)
    -

    """



    grids = self.predictor.predict_batch(image)
    argmax = tf.math.argmax(grids, axis=3)   # shape (batch, rows, cols)

    # argmax gives index

    # Take grid of argmax
    # pass to convolution
    # in each window
    # highest count argmax is what to zero
    # zero that logit value across all of window
    # highest remaining is how close we came to having non unanimous
    # It might be :
    # - already be predicted in the window (just not the most common), or
    # - the highest non predicted label

    # Across windows, remember the highest such non-most common confidence




    grid_slices = grids[:, 0, 0, 0]# HACK: some metric from the grid. Conf of 0

    logits = self.model([image, self.sparse_all_ones])
    return logits, grid_slices
