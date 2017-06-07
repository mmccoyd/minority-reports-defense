"""Code for reporting.

Use 'predict' to return tensors needed to compute summary metrics.
"""

from keras import backend as K
from keras.engine.topology import Layer
import numpy as np
import tensorflow as tf

#from data import NUM_LABELS

DEBUG = False

def d_print(tensor):
  """Print tensor name, shape, and value. Wrong shape is a common error."""
  if DEBUG:
    return tf.Print(tensor, [K.shape(tensor), tensor],
                    'call() ' + tensor.name + ' ', first_n=3, summarize=20)
  return tensor

class LayerClassRate(Layer):
  """Classification rates. Returns bool arrays by classification.

  Constructor controls whether background array is returned.
  Targets will be returned if passed to call().
  """
  #def __init__(self, **kwargs):
  #  super(LayerClassRate, self).__init__(**kwargs)

  def call(self, inputs, **kwargs):
    """Return bool arrays of which images are correct, normal, tgt.

    In tensors list: [gold_int, logit, [tgt_int]]  with tgt_int optional
    Out tensor     : [[g, t],  [g, t],  ...]  with t optional
    """
    # Predicted
    logit = inputs[1]
    pred_int = d_print(tf.argmax(logit, axis=1, name='pred_int')) # ->int64

    # Are Correct
    gold_int = d_print(tf.squeeze(inputs[0], axis=1, name='gold_int'))
    are_gold = d_print(tf.equal(pred_int, gold_int, name='are_gold'))
    ret_list = [are_gold]

    # Are Target
    if len(inputs) == 3:
      tgt_int = inputs[2]
      are_tgt = d_print(tf.equal(pred_int, tgt_int, name='are_tgt'))
      ret_list.append(are_tgt)

    # Return as stack
    return d_print(K.stack(ret_list, axis=1))

  def compute_output_shape(self, input_shape):
    return (input_shape[0][0], 1) # really wants first dim to be batch size


def find_rates(are_x: np.ndarray, uses_tgt=False):
  """Find rates of: gold, other, [tgt]."""
  num_img = len(are_x)  # how many images there were
  if DEBUG:
    print('\nfind_rates():\n Num images {}\n are_x dim{}\n are_x\n{}'.format(
      num_img, are_x.shape, are_x))

  # Get gold
  are_gold = are_x[:, 0]
  gold = np.sum(are_gold)/num_img

  # Derive other  (pending target)
  other = 1.0 - gold
  res = {'gold': gold, 'other': other}

  # Get target
  if uses_tgt:
    are_tgt = are_x[:, 1]
    tgt = np.sum(are_tgt)/num_img
    res['other'] = res['other'] - tgt
    res['tgt'] = tgt

    # Should test for sanity
  return res

KEYS = ['gold', 'other', 'back']
def print_rates_head(rates_stddv: {}):
  """Helper to show us what is getting printed."""
  print(' '.join([k for k in KEYS if k in rates_stddv.keys()]))

def print_rates(theset, rates_stddv: {}, keys=None):  # {metric: (mean, sd)}
  """Print stats nicely."""
  if keys is None:
    keys = KEYS
  #print('Keys list', ' '.join([k for k in KEYS if k in rates_stddv.keys()]))
  print('{:<11}'.format(theset), end=' ')
  mean_str, std_str = '', ''
  for key in keys:
    if key in rates_stddv.keys():
      mean, std = rates_stddv[key]
      mean_str += '& {:6.2f} '.format(mean * 100)
      std_str += '& {:5.2f} '.format(std * 100)
  print(mean_str, '   ', std_str)
