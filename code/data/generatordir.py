## generatordir.py -- provide (attack) images from directory as generator
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Provide (attack) images from directory as generator."""

import glob
from  os.path import join, split, splitext
import re

from typing import Tuple
import numpy as np

from data.util import read_png

IMG_SHAPE = (28, 28, 1)
REC_DTYPE = [
  ('id', 'i4'), ('label', 'i4'),
  ('col', 'i2'), ('row', 'i2'), ('size', 'i2'),
  ('target', 'i1'),
  ('image', 'f4', IMG_SHAPE)]
"""Data to provide from file name, as member."""

# pylint: disable=anomalous-backslash-in-string
FILE_RE = re.compile(
  "^id(\d+)_true(\d+)_col(\d+)_row(\d+)_size(\d+)_attack\d+_as(\d+)$")
"""RE to get attack data from file name."""

def parse_file_name(name: str) -> Tuple[int, int, int, int, int]:
  """From file name return: (id, true, col, row, size, target)"""
  match = FILE_RE.match(name)
  if not match:
    raise ValueError("File name not expected pattern", name)
  return match.groups()

class GenFactoryDir(object):
  """Create generators to return existing (attack) images, as 'validation' set.

     Labels are ints.
  """
  # pylint: disable=too-many-instance-attributes

  def __init__(self, dir_name: str,
              ) -> None:
    """Save data.
    args: directory to read attack images from.
    """
    # Save args
    self.dir_name = dir_name

    # Enumerate .png files in dir
    attack_files = glob.glob(join(self.dir_name, '*.png'))
    attack_files.sort()

    # Make record array
    self.records = np.rec.array(np.zeros((len(attack_files),), dtype=REC_DTYPE))

    # Load and save images, positions, and labels
    for i, png_path in enumerate(attack_files):
      # Parse file name
      (head, tail) = split(png_path)
      (root, _) = splitext(tail)
      print('Generator Dir', root)

      # Read image
      png = read_png(join(head, root))
      assert png.shape == (28, 28, 1)

      # Store in array
      self.records[i] = parse_file_name(root) + (png,)

    # Assert shapes
    assert self.records.image.shape[1:] == IMG_SHAPE

    # Set meta data
    self.batch_size = self.records.image.shape[0]
    self.valid_batches = 1  # HACK

  # No set_split()
  # No _descride()    TODO
  # No save/load_ratio_perm()
  # No randomize()

  def gen(self, as_tuple: bool = True
         ):  # -> Iterator[Union[Tuple[np.ndarray, np.ndarray],
             #    List[np.ndarray]]]:
    """HACK    Flow all images as (img, lab) or [img, lab].
    # TODO add batch size so not do e.g. 5000 attacks as once
    """
    # Loop infinitely, yielding batches of data
    while True:
      tup = self.records.image, self.records.label
      yield tup if as_tuple else list(tup)

  def valid(self, as_tuple=True):
    """Wrapper around gen with from_train=False."""
    return self.gen(as_tuple=as_tuple)
