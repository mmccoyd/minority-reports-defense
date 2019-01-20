## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Internal config constants."""

from collections import namedtuple
import re

_REPS_DIR = (
  'probes_size{size}_conf{conf}_rep{rep}_start{start_img:03d}_{now}')
"""Under STORE_BASE_ATTACK: directories for each experiment repetition results.
   So ../results/attacks_<timestamp>_<args>/attacks0/"""

_REPS_DIR_RE = re.compile(
  'probes_size(\d+)_conf((\d*[.])?\d+)_rep(\d+)_start(\d+)_(\d+)_(\d+)')
"""RE to find repository batch sub dirs."""

_ORIG_DIR = 'orig'
"""Under REPS_DIR: Folder with original images of attacks."""

_ATTACK_DIR = 'attack'
"""Under REPS_DIR: Folder with attack images."""



def parse_dir(dir_match):
  """Split rep batch dir into named tuple (size, conf, dir_rep, start, name)."""
  return Dir(int(dir_match.group(1)), float(dir_match.group(2)),
             int(dir_match.group(4)), int(dir_match.group(5)),
             dir_match.group(0))

Dir = namedtuple('Dir', ['size', 'conf', 'dir_rep', 'start', 'name'],
                 rename=True)
"""Named tuple for rep batch dir parts."""

_README = """\
# Least likely labels and attack result/images on them for all pixel model

Directory contains, for the all pixel model:

- Predictions for range of validation images
  with a least likely label chosen for each,
  done for each repetiton of model and dataset.
  Stored as:
  * Log file spanning all repetitions, targets_log.txt.
  * Text file of predictions for each repetition, gzip'd.

- Attack results, for the least likely targets, for different
  occlude, confidence, date with:
  - Log file
  - Rep directories (done) with:
    * Log, graphing successful positions
    * Metadata on successfull attack images
    * Attack images
    * Sub dir orig/ of base images of successful attacks.
"""
"""README file contents for attacks dir."""
