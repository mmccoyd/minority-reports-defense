## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Stand alone functions."""

def occlude_size(patch: int, stride: int):
  """Occlude to ensure coverage mid image.

  To cover patch, occlude size needed is:
    - stride == 1: occlude = patch + 2 * stride
    - stride >= 2: occlude = patch + 3 * stride - 1

  >>> occlude_size(3, 1)
  5
  >>> occlude_size(3, 2)
  8
  """
  if stride == 1:
    occlude = patch + 2
  else:
    occlude = patch + 3 * stride - 1
  return occlude
