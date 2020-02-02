## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Provide (attack) images from directory as generator.
"""

import glob
from  os.path import join, split, splitext

import numpy as np

#from data.set_mnist import SHAPE
from data.set_gtsrb import SHAPE  # to assert data read makes sense
import attack.store_attack  # for parse_file_name
from data.util import read_png_gray, read_png_color

DEBUG = False

class GenFactoryDir(object):
  """Create generators to return existing (attack) images, as 'validation' set.

  Labels are ints.
  Only the 'valid' part/slice is provided, as use is for attack images.
  """
  # pylint: disable=too-many-instance-attributes

  def __init__(self, dir_name: str) -> None:
    """Save attack images. Create generator to retrieve.

    args: directory to save and retrieve attack images under.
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

      # Read image
      png = read_png_color(join(head, root))

      # From first image, store shape as our shape, create proper shape array
      if i == 0:
        self.shape = png.shape
        print('Generator Dir: Image shape:', self.shape, flush=True)
        self.rec_dtype = [ # as returned from here (drops conf, adds image)
          ('id', 'u2'),
          ('trueLab', 'u1'), # original label
          ('target', 'u1'), ('patch', 'u1'),
          ('row', 'u1'), ('col', 'u1'),
          ('image', 'f4', self.shape)]
        self.records = np.rec.array(
          np.zeros((len(attack_files),), dtype=self.rec_dtype))

      # Check image has proper shape
      assert png.shape == self.shape, (self.shape, png.shape)

      # Store in array tuple of name data plus image itself
      self.records[i] = attack.store_attack.parse_file_name(root) + (png,)

      if DEBUG and i in range(3):
        print('Generator Dir: ', root)
        meta = self.records[i][
          ['id', 'trueLab', 'target', 'patch', 'row', 'col']]
        print('  Image {}  {}\n    {}'.format(i, meta, meta.dtype))

    # Assert shapes
    assert self.records.image.shape[1:] == SHAPE

    # Set meta data
    self.batch_size = self.records.image.shape[0]
    self.valid_batches = 1  # HACK

  # No set_split()
  # No _descride()    TODO
  # No save/load_ratio_perm()
  # No randomize()

  @property
  def slice_whole(self) -> slice:
    """Slice defining validation data."""
    return slice(0, self.batch_size)

  def get_data(self, part_slice: slice):
    """Return numpy record array of [id, label, image]

    Use: access to details of the attack images: col, row, etc.
    """
    return self.records[part_slice]

  def get_gen(self, _part_slice: slice, as_tuple: bool = True,
              _batch_size: int = None
             ):
    """Flow one all image batch as (img, lab) or [img, lab]"""
    # TODO add batch size so not do e.g. 5000 attacks as once
    # Loop infinitely, yielding all data
    while True:
      tup = self.records.image, self.records.trueLab
      yield tup if as_tuple else list(tup)
