## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Tabulate quantification success of attacks.

Input:
  logs and success image lists of attack.main_quantify
"""

import os
import os.path
import re

import numpy as np

from config import RESULTS_BASE
from attack.store_attack import ATTACK_COLS

ATTACK_BASE = os.path.join(RESULTS_BASE, 'attack_t')
REP_RE = re.compile('size(\d+)_conf((\d*[.])?\d+).+rep(\d+)') # sub dir

LOG_FILE = 'attack_log.txt'   # Gives image ids tried
IMAGE_RE = re.compile('New image') # Point in log of trying each image

META_FILE = 'attack_meta'     # Gives success positions

def main(args):
  """For subdirs, scan log for completed base images, scan file for success.

  Each sub dir is one match of obscure size and desired confidence.
  """
  lines = []

  entries = os.scandir(ATTACK_BASE)
  for entry in entries:
    if entry.is_dir():   # For each sub dir (a setup of size and confidence)
      # Get setup details
      match = REP_RE.search(entry.name)
      size, conf, rep = match.group(1), match.group(2), match.group(4),

      # Find number base images started to try, by parsing notice lines in log
      num_bases = 0
      log = os.path.join(ATTACK_BASE, entry.name, LOG_FILE)
      with open(log) as log_file:
        for line in log_file:
          match = IMAGE_RE.search(line)
          if match:
            num_bases += 1

      # Open meta data file
      meta_path = os.path.join(ATTACK_BASE, entry.name, META_FILE)
      attacks = None
      if os.path.exists(meta_path):
        array = np.loadtxt(meta_path, dtype=ATTACK_COLS, ndmin=2, skiprows=2)
        array = array.view(np.recarray)
        num = array.size

        _uniq = np.unique(array.id).size
        rate = _uniq / num_bases
        _avg = num / _uniq

      lines.append(
        'size {}, conf {} rep {}:  bases {: >3},  rate {:4.2f}, '
        'avg of succ {:5.1f} name {}'.format(
          size, conf, rep,
          num_bases, rate,  _avg, entry.name
        ))

  print('\n'.join(sorted(lines)))


if __name__ == '__main__':
  main(0)
