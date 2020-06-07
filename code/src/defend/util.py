## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Utilities for models.
"""
import numpy as np
import pandas as pd
import scipy
import tensorflow as tf

def confidence(_y_true, y_pred):
  """Return confidence of top output label, from logits.

  Usage:
  from defend.util import confidence # as logging metric in training
  model_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
                     optimizer=OPTIMIZER, metrics=['accuracy', confidence])
  """
  del _y_true
  return tf.reduce_mean(
    tf.reduce_max(tf.nn.softmax(y_pred), axis=1), name='confidence')

def print_pred(logits, print_logits = False):
  """Print predicted, confidence, and logits."""
  class_ = np.argmax(logits)
  soft_max = scipy.special.softmax(logits)
  conf = soft_max[class_]
  print(f' pred: {class_}, conf {conf * 100:7.3f}')
  if print_logits:
    print(pd.DataFrame({'logit': logits, 'softmax': soft_max}, None).T)
