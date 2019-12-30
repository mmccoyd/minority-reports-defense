## Copyright (C) 2017, Steven Chen <scchen@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Bookkeeping class that tracks all possible metrics.

Contains all current implemented metrics, in ordered dict.
"""

import sys
import inspect
from collections import OrderedDict

#from .m_example import ExampleMetric
from .m_num_grid_predictions import NumGridPredictionsMetric
from .m_search_attack import SearchAttackMetric
from .m_second_greatest_full_softmax import SecondGreatestSoftMaxMetric
#from .m_unanimous_vote import UnanimousVoteMetric

METRICS = OrderedDict([
  # key, class name
  # ('example', ExampleMetric),
  ('num_distinct_grid_predictions', NumGridPredictionsMetric),
  ('second_greatest_full_soft', SecondGreatestSoftMaxMetric),
  ('search_attack', SearchAttackMetric),
#  ('unanimous_vote', UnanimousVoteMetric),
])

# clsmembers = inspect.getmembers(sys.modules[__name__], inspect.isclass)
# print(clsmembers)
