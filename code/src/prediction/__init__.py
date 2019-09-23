## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Store or retrieve grid or all_pixel predicts, benign or attack, at store_base.

Saves a dict of all_pixel and grid predictions for each rep.

Loads those when asked.

Access which part of the predictions by an enum {whole|half1|half2}.
"""

from .store_pred import PredStore
from .store_target import PredTargetStore

class Part(object):
  """Detail partitions of the prediction data. Numbers may change."""
  whole = 2 # all the predictions
  half1 = 3  # first half of predictions
  half2 = 4  # second half of predictions
