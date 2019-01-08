## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Internal config constants."""

import re

_REPS_DIR = (
  'attacks_size{size}_conf{conf}_rep{rep}_start{start_img:03d}_{now}')
"""Under STORE_BASE_ATTACK: directories for each experiment repetition results.
   So ../results/attacks_<timestamp>_<args>/attacks0/"""

_REPS_DIR_RE = re.compile(
  'attacks_size(\d+)_conf((\d*[.])?\d+)_rep(\d+)_start(\d+)_(\d+)_(\d+)')
