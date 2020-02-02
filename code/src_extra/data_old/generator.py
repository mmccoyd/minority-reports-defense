## Copyright (C) 2017, 2018, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Load and randomize/split train (test), or load already randomized/split."""

from typing import List, Tuple
import os.path

import tensorflow as tf
from tensorflow.data import Dataset
import tensorflow.data.experimental
import numpy as np

import data.part # for Part
import data.util

DEBUG = False

_TRAIN_RATIO = 0.9

class GenFactoryBase(object):  # TODO maybe rename RandomSplit
  """This baseclass implements slice property for subclasses."""

  def __init__(self):
    pass

  @property
  def slice_train(self) -> slice:
    """Slice defining training data."""
    return self._get_part_slice(data.part.Part.train)

  @property
  def slice_valid(self) -> slice:
    """Slice defining validation data."""
    return self._get_part_slice(data.part.Part.valid)

  @property
  def slice_val1(self) -> slice:
    """Slice defining first half of validation data."""
    return self._get_part_slice(data.part.Part.val1)

  @property
  def slice_val2(self) -> slice:
    """Slice defining second half of validation data."""
    return self._get_part_slice(data.part.Part.val2)

  def _get_part_slice(self, part) -> slice:
    """Return part begin, end slice for TRAIN/VALID/VAL1/VAL2.

    Part of generator as split ratio is not part of the whole dataset.
    """
    # Get valid part midpoint
    val1_end = self.train_end + int((self.valid_end - self.valid_start) // 2)

    # Choose start, end by part
    if part == data.part.Part.train:
      start, end = self.train_start, self.train_end
    elif part == data.part.Part.valid:
      start, end = self.valid_start, self.valid_end
    elif part == data.part.Part.val1:
      start, end = self.valid_start, val1_end
    elif part == data.part.Part.val2:
      start, end = val1_end, self.valid_end
    else:
      raise ValueError("Bad part: {}".format(part))

    return slice(start, end)

  def debug_check_gen(_self, gen, log_dir='.', log_name='debug_gen_out.txt'):
    """Sort and print first batch of generator; sanity check of labels."""
    imgs, labels = next(gen)
    sorts = np.argsort(labels)
    imgs, labels = imgs[sorts], labels[sorts]
    with open(os.path.join(log_dir, log_name), 'w') as log:
      for img, lab in zip(imgs, labels):
        log.write('True Label {}\n'.format(lab))
        log.write(data.util.img_to_str(img))
        log.write('\n')

def make_names(labels, ids):
  """Make images names from list of labels and global id."""
  names = np.empty(labels.size, dtype='<U11') # 'c9_i69999' class, id
  name_fmt = 'c{:0>1d}_i{:0>5d}'

  for i, (label, id_num) in enumerate(zip(labels, ids)):
    names[i] = name_fmt.format(label, id_num)
  return names


class GenFactory(GenFactoryBase):  # TODO change to RandomSplitSimple
  """
  Generator factory for train/validation data, each with: id, label, image.

  Load data, randomomize, split to train/validation.

  Randomization may be new or loaded from file.

   - Store as members
   - Provide generator access to
   - Provide slices defining limits of TRAIN/VALID/,, informed by ratio and trim

  Any trimming of the training data occurs before it is loaded here, by dataset.

  Training:
      Foo(gen_fact.train(), gen_fact.train_batches,
          gen_fact.valid(), gen_fact.valid_batches,)

  Separate Validation:
    To get n from validation:
      Foo(gen_fact.valid(), gen_fact.valid_batches,)

  Enumerate with ids:

   want id, image, label from existing validation

    We use the same size of batch for train and validate,
      though that is not needed.
    Image values are whatever is in provided arrays.
    Labels are ints.
  """
  # pylint: disable=too-many-instance-attributes

  def __init__(self, images: np.ndarray, labels: np.ndarray,
               rec_dtype: List,
               batch_size: int = 128,
               start_id: int = 0, # for later use with test data
              ) -> None:
    # pylint: disable=too-many-arguments
    """Save data.

    args:
      images: array of images in format desired, e.g. [-0.5, 0.5] or [0,1]
      labels: array of int labels

    batch_size and train ratio may cause orphaned data at end of epoch.
    """
    # Assert inputs: hard labels, images and labels same length.
    assert images.shape[1] == images.shape[2], ('not squares', images.shape)
    assert len(labels.shape) == 1, ('not hard labels', labels.shape)
    assert len(labels) == len(images), ('not same', len(labels), len(images))

    self.train_ratio = _TRAIN_RATIO

    # Save shape, num_labels. Log.
    self.shape = images.shape[1:]  # own shape <- shape of input images
    self.num_labels = np.unique(labels).size
    print('GenFactory: image shape: {}, num labels {}'.format(
      self.shape, self.num_labels))

    # Save other meta info
    self.batch_size = batch_size

    # Record array for data: ids, labels, tracks, images.  (from start id)
    end_id = start_id + labels.size
    self.rec_dtype = rec_dtype
    ids = np.arange(start_id, end_id)
    self.records = np.rec.fromarrays(
      [ids, labels, make_names(labels, ids), images],
      dtype=self.rec_dtype)

    # Calculate number of batches
    self.batches = labels.size // self.batch_size
    assert self.batch_size < labels.size, (self.batch_size, labels.size)

    # Sparsity
    self.ones = np.ones((1,) + self.shape[:-1] + (1,), dtype=np.float32)

    self._set_split()
    self._describe()

  def _set_split(self) -> None:
    """Set train and validate start end points based on ratio."""
    # pylint: disable=attribute-defined-outside-init

    # Train
    self.train_batches = int(self.batches * self.train_ratio)
    self.train_start = 0
    self.train_end = self.train_start + self.train_batches * self.batch_size

    # Validate
    self.valid_batches = self.batches - self.train_batches
    self.valid_start = self.train_end
    self.valid_end = self.valid_start + self.valid_batches * self.batch_size

  def _describe(self) -> None:
    """Print details of data for record of training."""
    print('GenFactory: batch size {}'.format(self.batch_size))
    for (name, elem, bat) in [
        ('All', self.records.trueLab.size, self.batches),
        ('Train', self.train_end - self.train_start, self.train_batches),
        ('Valid', self.valid_end - self.valid_start, self.valid_batches),
        ('Extras', self.records.trueLab.size - self.valid_end, 0),
      ]:
      print('  {name:<20}  {elem:>7,d} elements, {bat:>5,d} batches.'.format(
        name=name, elem=elem, bat=bat))

  def randomize(self, perm: np.ndarray = None) -> None:
    """Randomize the data and labels in sync. Train/Valid split points stay."""
    if perm is None:
      perm = np.random.permutation(self.records.trueLab.size)
    else:
      perm = perm.copy()
    assert perm.shape == self.records.id.shape, (
      perm.shape, self.records.id.shape)

    # Randomize based on image ids, not array locations.
    #   perm is id desired in each array location
    argsort_indx = self.records.argsort(order='id') # where each id is
    perm_on_existing = argsort_indx[perm]  # where to get each id of perm
    self.records = self.records[perm_on_existing]

  def get_names(self, part_slice: slice):
    """Return numpy record array of [name]"""
    return self.records.name[part_slice]

  def get_data(self, part_slice: slice):
    """Return numpy record array of [id, label, image]"""
    return self.records[part_slice]

  def get_gen(self, part_slice: slice, as_tuple: bool = True,
              batch_size: int = None
              ):  # -> Iterator[Union[Tuple[np.ndarray, np.ndarray],
                       #      List[np.ndarray]]]:
    """Flow full batches of (image, lab) or [image, lab].

    Lose any end partial batch."""
    step = batch_size or self.batch_size

    # Loop infinitely, yielding batches of data, +1 so miss if would fall short
    d_count = 0
    while True:
      for cur in range(part_slice.start, part_slice.stop - step + 1, step):
        # Yield batch
        batch = slice(cur, cur+step)
        tup = (self.records.image[batch], self.records.trueLab[batch])
        yield tup if as_tuple else list(tup)


  def get_dataset(self, part_slice: slice, occlude_size: int = None,
                  coord: Tuple[int, int] = None
                  ) -> Dataset:
    """Create tf.data.Dataset, possiblily partially occluding images.

    As all models take image + sparsity, we always generate with sparsity mask.

    Arguments:
    - part_slice: train, validation, or test data.
    - occlude_size: None = No occlude, int = size of random or fixed occlude
    - coord: None = No or random occlude, (row, col) = top left of fixed occlude

    Return: Dataset of: ((image, sparsity), trueLab), batched
    """
    def gen_occlude(cache_size: int = 64):
      """Yield random sparsity masks."""
      # Masks with propper occlude size
      masks = data.util.mask_array(self.shape, occlude_size)
      rows, cols = masks.shape[:2]

      while True:
        # Random coords for occlude corner
        coords = np.random.rand(cache_size, 2)   # 0..1, floats
        coords = np.floor(coords * np.array([[rows, cols]]))#0..rows-1, floats
        coords = coords.astype(np.int32)  # 0..rows-1, ints

        # Yield from coords
        for row, col in coords:
          yield masks[row, col]

    # Data
    image = Dataset.from_tensor_slices(self.records.image[part_slice])
    trueLab = Dataset.from_tensor_slices(self.records.trueLab[part_slice])

    # Sparsity
    if not occlude_size:
      sparse = Dataset.from_tensor_slices(self.ones).repeat() # all ones
    else:
      # if corner
      # occlude_mask = ones
      #    then clear part, repeat, return
      # else
      sparse = Dataset.from_generator(
        gen_occlude,
        tf.float32,
        output_shapes = tf.TensorShape(list(self.shape[:2] + (1,)))
      )

    # Pair image and sparse
    image_sparse = Dataset.zip((image, sparse))

    # Occlude image, possibly
    if occlude_size:
      image_sparse = image_sparse.map(
        lambda img, spa: (np.multiply(img, spa), spa))

    return (Dataset.zip((image_sparse, trueLab)).batch(self.batch_size))
