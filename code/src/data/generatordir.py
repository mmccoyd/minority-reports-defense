## generatordir.py -- provide (attack) images from directory as generator
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Provide (attack) images from directory as generator."""

import glob
from  os.path import join, split, splitext

import numpy as np

from data.util import read_png
from attack.util_attack import parse_file_name

IMG_SHAPE = (28, 28, 1)
"""Data to provide from file name, as member."""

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

    # Load and save images, positions, and labels
    for i, png_path in enumerate(attack_files):
      # Parse file name
      (head, tail) = split(png_path)
      (root, _) = splitext(tail)
      print('Generator Dir', root)

      # Read image
      png = read_png(join(head, root))

      # From first image, store and print shape, create proper shape array
      if i == 0:
        self.shape = png.shape
        print('Image shape:', self.shape)
        self.rec_dtype = [
          ('id', 'i4'), ('label', 'i4'),
          ('row', 'i2'), ('col', 'i2'), ('size', 'i2'),
          ('target', 'i1'),
          ('image', 'f4', self.shape)]
        self.records = np.rec.array(
          np.zeros((len(attack_files),), dtype=self.rec_dtype))

      # Check image has proper shape
      assert png.shape == self.shape, (self.shape, png.shape)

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
