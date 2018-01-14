## Copyright (C) 2017, 2018, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Load and randomize/split train (test), or load already randomized/split."""

import json
import numpy as np

class GenFactory(object):
  """
  Generator factory for train/validation data, each with: id, label, image.

  Creation
   a) Load, randomize, and split train; load test, or
   b) Load randomized and split train; load test

   - Store as members
   - Provide generator access to

  Any trimming of the training data occurs before it is loaded here.

  Training:
      (x_train, y_train), (_, _) = data.mnist.load_data()
      gen_fact = GenFactory(x_train, y_train)
      gen_fact.randomize()
      gen_fact.save_ratio_perm(perm_file)
      Foo(gen_fact.train(), gen_fact.train_batches,
          gen_fact.valid(), gen_fact.valid_batches,)

  Separate Validation:
    To get n from validation:
      (x_train, y_train), (_, _) = data.mnist.load_data()
      gen_fact = GenFactory(x_train, y_train)
      gen_fact.load_ratio_perm(perm_file)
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
               batch_size: int = 128,
               train_ratio: float = 0.9,
               start_id: int = 0, # for test data
              ) -> None:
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
    self.shape = images.shape[1:]
    assert self.shape[0] == self.shape[1], self.shape
    self.num_labels = np.unique(labels).size
    print('Image shape: {}, num labels {}'.format(self.shape, self.num_labels))

    # Save meta info
    self.batch_size = batch_size
    self.train_ratio = train_ratio

    # Record array for data, label string sized as needed
    end_id = start_id + len(labels)
    max_id_len = len(str(end_id - 1))
    self.rec_dtype = [
      ('id', 'S{d}'.format(max_id_len)),
      ('label', 'i4'), ('image', 'f4', self.shape)]
    self.records = np.rec.array(np.zeros((len(labels),), dtype=self.rec_dtype))

    # Record contents: id, label, image
    id_int = np.arange(start_id, end_id)
    self.records.id = id_int.astype('S{d}'.format(max_id_len))
    self.records.label = labels
    self.records.image = images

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
        ('All', self.records.label.size, self.batches),
        ('Train', self.train_end - self.train_start, self.train_batches),
        ('Valid', self.valid_end - self.valid_start, self.valid_batches),
        ('Extras', self.records.label.size - self.valid_end, 0),
      ]:
      print('  {name:<20}  {elem:>7,d} elements, {bat:>5,d} batches.'.format(
        name=name, elem=elem, bat=bat))

  def save_ratio_perm(self, out_file):# TextIOBase):
    """Save ratio and current permutation to file."""
    out_file.write("train/validate ratio followed by "
                   "all image indices, train and validation.\n")
    out_file.write(str(self.train_ratio))
    out_file.write("\n")
    out_file.write(json.dumps(self.records.id.tolist()))

  def load_ratio_perm(self, in_file):# TextIOBase):
    """Load ratio and current permutation from file."""
    _ = in_file.readline() # Ignore the comment line
    self.train_ratio = float(in_file.readline())
    perm = np.asarray(json.loads(in_file.readline()))
    self.randomize(perm)

  def randomize(self, perm: np.ndarray=None) -> None:
    """Randomize the data and labels in sync. Train/Valid split points stay."""
    if perm is None:
      perm = np.random.permutation(self.records.label.size)
    else:
      perm = perm.copy()
    assert perm.shape == self.records.id.shape, (
      perm.shape, self.records.id.shape)

    # Randomize based on image ids, not array locations.
    #   perm is id desired in each array location
    argsort_indx = self.records.argsort(order='id') # where each id is
    perm_on_existing = argsort_indx[perm]  # where to get each id of perm
    self.records = self.records[perm_on_existing]

  def gen(self, from_train: bool = True, as_tuple: bool = True,
          batch_size: int = None
         ):  # -> Iterator[Union[Tuple[np.ndarray, np.ndarray],
                       #      List[np.ndarray]]]:
    """Flow batches as (img, lab) or [img, lab]. Lose any end partial batch."""
    step = batch_size or self.batch_size

    if from_train:
      start, end = self.train_start, self.train_end-step+1
    else:
      start, end = self.valid_start, self.valid_end-step+1

    # Loop infinitely, yielding batches of data
    while True:
      for cur in range(start, end, step):
        batch = slice(cur, cur+step)
        tup = self.records.image[batch], self.records.label[batch]
        yield tup if as_tuple else list(tup)

  def train(self, as_tuple=True, batch_size=None):
    """Wrapper around gen with from_train=True."""
    return self.gen(from_train=True, as_tuple=as_tuple, batch_size=batch_size)

  def valid(self, as_tuple=True, batch_size=None):
    """Wrapper around gen with from_train=False."""
    return self.gen(from_train=False, as_tuple=as_tuple, batch_size=batch_size)
