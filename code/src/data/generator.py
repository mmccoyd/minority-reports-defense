## Copyright (C) 2017, 2018, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Load and randomize/split train (test), or load already randomized/split."""

from typing import List

import numpy as np

import data
import data.generator_simple

DEBUG = False


class GenFactoryBase(object):
  """This baseclass implements slice property for subclasses."""

  def __init__(self):
    pass

  @property
  def slice_train(self) -> slice:
    """Slice defining training data."""
    return self._get_part_slice(data.Part.train)

  @property
  def slice_valid(self) -> slice:
    """Slice defining validation data."""
    return self._get_part_slice(data.Part.valid)

  @property
  def slice_val1(self) -> slice:
    """Slice defining first half of validation data."""
    return self._get_part_slice(data.Part.val1)

  @property
  def slice_val2(self) -> slice:
    """Slice defining second half of validation data."""
    return self._get_part_slice(data.Part.val2)

  def _get_part_slice(self, part) -> slice:
    """Return part begin, end slice for TRAIN/VALID/VAL1/VAL2.

    Part of generator as split ratio is not part of the whole dataset.
    """
    # Get valid part midpoint
    val1_end = self.train_end + int((self.valid_end - self.valid_start) // 2)

    # Choose start, end by part
    if part == data.Part.train:
      start, end = self.train_start, self.train_end
    elif part == data.Part.valid:
      start, end = self.valid_start, self.valid_end
    elif part == data.Part.val1:
      start, end = self.valid_start, val1_end
    elif part == data.Part.val2:
      start, end = val1_end, self.valid_end
    else:
      raise ValueError("Bad part: {}".format(part))

    return slice(start, end)


class GenFactory(GenFactoryBase):
  """
  Generator factory for train/validation data, each with: id, label, image.

  Creation
   a) Load, randomize, and split train; load test, or
   b) Load randomized and split train; load test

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
               train_ratio: float = 0.9,
               start_id: int = 0, # for test data
              ) -> None:
    # pylint: disable=too-many-arguments
    """Save data.

    args:
      images: array of images in format desired, e.g. [-0.5, 0.5] or [0,1]
      labels: array of int labels

    batch_size and train ratio may cause orphaned data at end of epoch.
    """
    # Assert hard labels, images and labels same length
    assert len(labels.shape) == 1, labels.shape
    assert len(labels) == len(images), (len(labels), len(images))

    # Get shape and num_labels, and print
    self.shape = images.shape[1:]  # own shape <- shape of input images
    assert self.shape[0] == self.shape[1], self.shape  # square images
    self.num_labels = np.unique(labels).size
    print('GenFactory: image shape: {}, num labels {}'.format(
      self.shape, self.num_labels))

    # Save meta info
    self.batch_size = batch_size
    self.train_ratio = train_ratio

    # Record array for data
    end_id = start_id + len(labels)
    self.rec_dtype = rec_dtype
    self.records = np.rec.fromarrays(
      [np.arange(start_id, end_id), labels, images,],
      dtype=self.rec_dtype)

    # Calculate number of batches
    self.batches = labels.size // self.batch_size
    assert self.batch_size < labels.size, (self.batch_size, labels.size)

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

  def get_data(self, part_slice: slice):
    """Return numpy record array of [id, label, image]"""
    return self.records[part_slice]

  def get_gen(self, part_slice: slice, as_tuple: bool = True,
              batch_size: int = None
              ):  # -> Iterator[Union[Tuple[np.ndarray, np.ndarray],
                       #      List[np.ndarray]]]:
    """Flow full batches of ([img, sparsity], lab) or [[img, sparsity], lab].

    Lose any end partial batch."""
    step = batch_size or self.batch_size

    sparsity = np.ones((step,) + self.shape[:-1] + (1,), dtype=np.float32)
    corner = np.ones((step,) + (2,), dtype=np.int32)

    if DEBUG:
      print('Generator get_gen numpy shapes: sparsity {}, batch {}'.format(
        sparsity.shape, self.records.image[0: step].shape),
            flush=True)

    # Loop infinitely, yielding batches of data, +1 so miss if would fall short
    while True:
      for cur in range(part_slice.start, part_slice.stop - step + 1, step):
        # Randomize sparsity
        sparsity[:, :, :, :] = 1.0
        rands = np.random.rand(step, 2)
        rands = np.floor(rands * np.array([[self.shape[0], self.shape[1]]]))
        rands = rands.astype(np.int32)
        for ind, (row, col) in enumerate(rands):
          sparsity[ind, row:row+step, col:col+step, 0] = 0.0

        # Yield batch
        batch = slice(cur, cur+step)
        tup = ([self.records.image[batch], corner], self.records.trueLab[batch])
        yield tup if as_tuple else list(tup)
