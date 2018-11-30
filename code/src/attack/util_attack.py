## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Utils for attack images.

Pick target labels for attacks, based on second and least likely.
"""

import os.path
from typing import Tuple
import numpy as np
import numpy.ma as ma

import attack
import store_attack
import model  # for _REPS_DIR, _ALL_PIXEL


def parse_file_name(name: str) -> Tuple[int, int, int, int, int]:
  """From attack image file name return: (id, true, row, col, size, target)"""
  match = attack.store_attack._ATTACK_RE.match(name)
  if not match:
    raise ValueError("File name not expected pattern", name)
  return match.groups()

def find_possible_targets(
    # inputs
    model_soft,  # soft max network
    rep: int,  # experiment of model weights
    cnn_logit,  # the model
    gen_fact,  # source of images
    models_path: str,  # base path of models
  ) -> None:
  """
  Make table of number of least predictions, with random as target.
  """
  # Load weights for full image model
  cnn_logit.load_weights(os.path.join(models_path,
                                      model._REPS_DIR.format(rep=rep),
                                      model._ALL_PIXEL))
  # Get validation predictions
  preds = model_soft.predict_generator(gen_fact.valid(as_tuple=True),
                                       gen_fact.valid_batches)
  # Get true labels
  true_labels = next(gen_fact.valid(
    batch_size=gen_fact.valid_batches * gen_fact.batch_size))[1]

  targets = most_and_least(preds, true_labels)

  print('targets\n', targets[:50])
