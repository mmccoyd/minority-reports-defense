## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Utils for attack images.
"""

from typing import Tuple

from config import ATTACK_RE

def parse_file_name(name: str) -> Tuple[int, int, int, int, int]:
  """From attack file name return: (id, true, row, col, size, target)"""
  match = ATTACK_RE.match(name)
  if not match:
    raise ValueError("File name not expected pattern", name)
  return match.groups()
