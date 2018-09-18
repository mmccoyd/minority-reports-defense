## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Utilities for models.
"""

import tensorflow as tf

def confidence(_y_true, y_pred):
  """Return confidence of top output label.

  Usage:
  from model.util import confidence # as logging metric in training
  model_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
                     optimizer=OPTIMIZER, metrics=['accuracy', confidence])
  """
  return tf.reduce_mean(tf.reduce_max(y_pred, axis=1), name='confidence')
