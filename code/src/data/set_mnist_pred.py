## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>,
##		       	    Neil Shah <neilshah430@berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

import prediction
import attack

"""
Constants about prediction grids dataset.

 load_data() is done by main....
"""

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

def load_data(predictionBase: str, attackBase: str):
  valid_store = prediction.get_store(predictionBase)
  attack_store = attack.get_store(attackBase)
  valid_pred_grid = valid_store.get_pred(DEFAULT_GET_REPETITIONS,
                                         prediction.Part.valid)
  attack_pred_generator = attack_store.load_gen_attacks(DEFAULT_GET_REPETITIONS)
  attack_pred_grid = attack_pred_generator.get_data(
    attack_pred_generator.slice_valid)[:, 2]
  (valid_pred_grid, attack_pred_grid)   # BUG? return this??
