## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Print multi channel diff sanity check between attack and original images."""

import argparse
import os

import data.util

NUM_PRINT

def main(args):
  """Print diff of some attack vs original images."""

  # CD to attack dir, for path simplicity
  os.chdir(args.dir)

  # Generator of attack images
  files = (file for file in os.listdir()[:NUM_PRINT] if file.endswith('.png'))

  for file in files:

    # Base image file path
    base = os.path.join('orig', '_'.join(file.split('_')[:2]) + '.png')
    print(base, file, flush=True)

    # Read images
    b_img = data.util.read_png(os.path.splitext(base)[0])
    a_img = data.util.read_png(os.path.splitext(file)[0])

    # Print dif
    print(data.util.img_to_str(b_img, a_img, per_channel=True))

def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(
    add_help=True, description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument(
    '-dir', default='.',
    help="Has attack images, with original in ./orig. "
         "(default: %(default)s)",
  )
  args = parser.parse_args()
  main(args)

if __name__ == '__main__':
  parse_args()
