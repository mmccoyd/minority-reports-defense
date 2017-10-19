"""Generate randomized trainning, validation datasets 
   from GTSRB training data.
"""

import json
import numpy as np

IMG_SHAPE = (48, 48, 3)

class GenFactory(object):
  """Create generators that return data for train or validation.

    We use the same size of batch for train and validate,
      though that is not needed.
    Image values are whatever is in provided arrays.
    Labels are ints.
    Tracks are ints.
  """

  def __init__(self, images, labels, tracks, batch_size = 128, 
               test_split = 0.3, train_ratio = 0.9):
    """Save data.
    args:
      images: array of images in format desired, e.g. [-0.5, 0.5] or [0,1]
      labels: array of int labels
      tracks: split train/valid and test based on tracks. 
              images and labels from 30% tracks are in holdout test.
      test_split: split images and labels into 70% train/valid, 30% holdout test. 
      train_ration: further split 70% from test_split to 90% train, 10% valid.
    batch_size, test_split, and train_ratio may cause orphaned data at end of epoch.
    """
    # Assert not softmax, images and labels same length
    assert len(labels.shape) == 1, labels.shape
    assert len(labels) == len(images), (len(labels), len(images))

    # Get and test image shape
    assert images.shape[1:] == IMG_SHAPE, images.shape[1:]

    # Save meta info
    self.batch_size = batch_size
    self.test_split = test_split
    self.train_ratio = train_ratio
    
    # Save labels, images, tracks
    self.records = np.rec.array(np.zeros((len(labels),), dtype=REC_DTYPE))
    self.records.label = labels
    self.records.image = images
    self.records.track = tracks

    # Calculate number of batches
    self.num_batches = labels.size // self.batch_size
    assert self.batch_size < labels.size, (self.batch_size, labels.size)

    self._randomize_data_use_tracks()
    self._set_split()
    self._describe()

  def _randomize_data_use_tracks(self):
    


  def _set_split(self):
    """Set train and validate start end points based on ratio."""
    # Train
    self.train_batches = int(self.num_batches * self.train_ratio)
    self.train_start = 0
    self.train_end = self.train_start + self.train_batches * self.batch_size

    # Validate
    self.valid_batches = self.num_batches - self.train_batches
    self.valid_start = self.train_end
    self.valid_end = self.valid_start + self.valid_batches * self.batch_size

  def _describe(self):
    """Print details of data for record of training."""
    print('GenFactory: batch size {}'.format(self.batch_size))
    for (name, elem, bat) in [
        ('All', self.records.label.size, self.num_batches),
        ('Train', self.train_end - self.train_start, self.train_batches),
        ('Valid', self.valid_end - self.valid_start, self.valid_batches),
        ('Extras', self.records.label.size - self.valid_end, 0),
      ]:
      print('  {name:<20}  {elem:>7,d} elements, {bat:>5,d} batches.'.format(
        name=name, elem=elem, bat=bat))

  def gen(self, from_train = True, as_tuple = True,
          batch_size = None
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
