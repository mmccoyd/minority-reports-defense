## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>,
##		       	    Neil Shah <neilshah430@berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Constants about prediction grids dataset.

 load_data() is done by main....
"""

import prediction
import attack

NAME = 'MNIST_PRED'
SHAPE = (25, 25, 5)  # 21 x 21 MNIST pred grid  + 2 padding on all sides
NUM_LABELS = 2
# NUM_TRAIN = 60000
# NUM_TEST = 10000
REC_TYPE = [  # Same as MNIST
  ('id', 'u4'), # 'S5'),  # strings '    0' .. '59999', and '60000' .. '69999')
  ('trueLab', 'u1'),  # 0 .. 9 labels, could do string, but hots are sequential
  ('image', 'f4', SHAPE),  # [0, 1] floats
]

DEFAULT_GET_REPETITIONS = 0
# Hack to always get repetition 0 for input predictions and attacks

def load_data(prediction_base: str, attack_base: str):
  """Return mnist_pred datasets, as (benign_preds, attack_preds)."""
  benign_store = prediction.get_store(prediction_base)
  attack_store = attack.get_store(attack_base)
  benign_pred_grid = benign_store.get_pred(DEFAULT_GET_REPETITIONS,
                                           prediction.Part.valid)
  attack_pred_generator = attack_store.load_gen_attacks(DEFAULT_GET_REPETITIONS)
  attack_pred_grid = attack_pred_generator.get_data(
    attack_pred_generator.slice_valid)[:, 2]
  return (benign_pred_grid, attack_pred_grid)
