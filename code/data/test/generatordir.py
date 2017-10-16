## generatordir.py -- Test the generator code
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Test the generator Factory Dir class."""

import argparse

import data.generatordir

def main(args):
  """Test creation"""
  data.generatordir.GenFactoryDir(args.dir)


def parse_args() -> None:
  """Parse arguments. Interface from command line to argument passing."""
  parser = argparse.ArgumentParser(add_help=True, description=__doc__)
  parser.add_argument(
    '-dir', metavar='dir', dest='dir', type=str,
    default='.',
    help="Directory to read attack images from.",
  )
  args = parser.parse_args()

  main(args)
  print('Done.')


if __name__ == '__main__':
  parse_args()
