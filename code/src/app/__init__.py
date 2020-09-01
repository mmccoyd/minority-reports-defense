## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Provide model store and apps to do main computations."""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'  # 0-INFO, 1-WARN, 2-ERROR, 3-FATAL

from .store import ModelStore
