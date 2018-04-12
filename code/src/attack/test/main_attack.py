## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENSE file in the root code directory.


"""
Verify attack image creation was done properly.

Check for differences, indicate where sticker is and its size.
"""

import argparse
import glob
import os.path
import numpy as np

from config import STICKER_SIZE
from config import DEFAULT_ATTACKBASE, DEFAULT_ATTACKS_DIR
from config import DEFAULT_ATTACKS_ORIG_DIR
from config import ATTACK_RE, ORIG_FMT
from data.util import read_png, img_to_str
from util_attack import parse_file_name

def main(args) -> None:
  """Load attack and orig. Confirm only 6x6 diff."""

  # Enumerate .png files in dir
  png_paths = glob.glob(os.path.join(args.attacks_dir, '*.png'))

  for path in png_paths:
    # Parse file name
    (head, tail) = os.path.split(path)
    (root, _) = os.path.splitext(tail)
    print('attack file', root)

    # Get details from file name
    id, true, s_row, s_col, size, target = parse_file_name(root)
    s_row, s_col = int(s_row), int(s_col)
    print('id', id, 'true', true, 'row', s_row, 'col', s_col, 'size', size)

    # Load attack and original
    attack = read_png(os.path.join(head, root))
    orig = read_png(os.path.join(head, DEFAULT_ATTACKS_ORIG_DIR,
                                 ORIG_FMT.format(id=id, true=true)))

    rows, cols, chan = orig.shape
    for row in range(rows):
      for col in range(cols):
        print('{:3.1f}'.format(orig[row, col, 0] + 0.5), end='')
      print()
    print(img_to_str(orig, attack))

    # Get what changed
    diff = attack - orig

    # Find changed rows and columns
    changed = np.argwhere(diff)
    rows_changed = np.amax(changed[:, 0]) - np.amin(changed[:, 0]) + 1
    cols_changed = np.amax(changed[:, 1]) - np.amin(changed[:, 1]) + 1

    # Assert change <= sticker allowed
    assert rows_changed <= STICKER_SIZE, (rows_changed, STICKER_SIZE)
    assert cols_changed <= STICKER_SIZE, (cols_changed, STICKER_SIZE)

    # Assert change == sticker reported location
    min_row = np.amin(changed[:, 0])
    min_col = np.amin(changed[:, 1])
    print('changed: top row', min_row, 'left col', min_col)
    assert min_row == s_row, (min_row, s_row)
    assert min_col == s_col, (min_col, s_col)

def parse_args() -> None:
  """Parse arguments. Interface from command line to argument passing."""
  parser = argparse.ArgumentParser(
    add_help=True, description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter)

  parser.add_argument(
    '-attacks-dir',
    default=os.path.join(DEFAULT_ATTACKBASE, DEFAULT_ATTACKS_DIR),
    help="Directory with attack images (default: %(default)s).",
  )

  args = parser.parse_args()
  main(args)
  print('Done, test attack.')

if __name__ == '__main__':
  parse_args()
