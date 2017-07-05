## generator.py -- provide train and validation data in batches
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Generate randomized datasets from data for training and validation.
"""

import numpy as np

class MyGen(object):
  """Return data as batches.
  """
  # pylint: disable=too-many-instance-attributes

  def __init__(self, images, labels,
               batch_size: int = 128, train_ratio: float = 0.9):
    """Save data."""
    self.img = images
    self.labels_int = labels

    self.data_size = self.labels_int.size
    self.batch_size = batch_size
    self.batches = self.data_size // self.batch_size
    assert self.batch_size < self.data_size, (self.batch_size, self.data_size)

    self.train_ratio = train_ratio

    self._update()
    self._describe()

  def randomize(self):
    """Randomize the data and labels in sync. Train/Valid split points stay."""
    perm = np.random.permutation(self.data_size)
    self.img = self.img[perm]
    #self.labels_hot = self.labels_hot[perm]
    self.labels_int = self.labels_int[perm]

  def _update(self):
    """Update the train and validate start end points and labels."""
    # pylint: disable=attribute-defined-outside-init

    # Train
    self.train_batches = int(self.batches * self.train_ratio)
    self.train_start = 0
    self.train_end = self.train_start + self.train_batches * self.batch_size
    self.train_labels_int = self.labels_int[self.train_start:self.train_end]

    # Validate
    self.valid_batches = self.batches - self.train_batches # not need same size
    self.valid_start = self.train_end
    self.valid_end = self.valid_start + self.valid_batches * self.batch_size
    self.valid_labels_int = self.labels_int[self.valid_start:self.valid_end]

  def _describe(self):
    """Print details of data for record of training."""
    print('MyGen: batch size {}'.format(self.batch_size))
    for (name, elem, bat) in [
        ('All', self.data_size, self.batches),
        ('Train', self.train_end - self.train_start, self.train_batches),
        ('Valid', self.valid_end - self.valid_start, self.valid_batches),
      ]:
      print('  {name:<20}  {elem:>7,d} elements, {bat:>5,d} batches.'.format(
        name=name, elem=elem, bat=bat))

  def train(self, as_tuple=True, batch_size=None):
    """Flow batches as (img, hot) or [img, hot]."""
    off = self.batch_size if batch_size is None else batch_size
    while True:
      for cur in range(self.train_start, self.train_end-off+1, off):
        if as_tuple:
          yield (self.img[cur:cur+off], self.labels_int[cur:cur+off])
        else:
          yield ([self.img[cur:cur+off], self.labels_int[cur:cur+off]])

  def valid(self, as_tuple=True, batch_size=None):
    """Flow batches as (img, hot) or [img, hot]. Losing last partial batch."""
    off = self.batch_size if batch_size is None else batch_size
    while True:
      for cur in range(self.valid_start, self.valid_end-off+1, off):
        if as_tuple:
          yield (self.img[cur:cur+off], self.labels_int[cur:cur+off])
        else:
          yield ([self.img[cur:cur+off], self.labels_int[cur:cur+off]])
