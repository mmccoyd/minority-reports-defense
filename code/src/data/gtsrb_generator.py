## gtsrb_generator.py -- generator for GTSRB images/labels
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>,
##                     Xinyu Liu <xinyuliu@berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Generate randomized trainning, validation datasets
   from GTSRB training data.
"""
import numpy as np

# IMG_SHAPE = (48, 48, 3)
# REC_DTYPE = [('image', 'f4', IMG_SHAPE), ('label', 'i4'), ('track', 'i4')]

class GenFactory(object):
  """Create generators that return data for train or validation.

    We use the same size of batch for train and validate,
      though that is not needed.
    Image values are whatever is in provided arrays.
    Labels are ints.
    Tracks are ints.
  """

  def __init__(self, images, labels, tracks, batch_size=128, train_ratio=0.9):
    """Save data.
    args:
      images: array of images in format desired, e.g. [-0.5, 0.5] or [0, 255]
      labels: array of int labels
      tracks: split images, labels to train and valid based on tracks.
              images and labels assoicated train_ratio amount of tracks are in train.
              images and labels assoicated 1-train_ratio amount of tracks are in valid.
    batch_size and train_ratio may cause orphaned data at end of epoch.
    """
    # Assert not softmax, images and labels same length
    assert len(labels.shape) == 1, labels.shape
    assert len(labels) == len(images), (len(labels), len(images))

    # # Get and test image shape
    # assert images.shape[1:] == IMG_SHAPE, images.shape[1:]

    # Get and test shape, num_labels, then print
    self.shape = images.shape[1:] # (48, 48, 3)
    assert self.shape[0] == self.shape[1], self.shape
    self.num_labels = np.unique(labels).size
    print('Image shape: {}, num labels {}'.format(self.shape, self.num_labels))

    # Save meta info
    self.batch_size = batch_size
    self.train_ratio = train_ratio

    # Save labels, images, tracks
    self.rec_dtype = [
      ('image', 'f4', self.shape), ('label', 'i4'), ('track', 'i4')]
    self.records = np.rec.array(np.zeros((len(labels),), dtype=self.rec_dtype))
    # self.records = np.rec.array(np.zeros((len(labels),), dtype=REC_DTYPE))
    self.records.image = images
    self.records.label = labels
    self.records.track = tracks

    # Calculate number of batches
    self.batches = labels.size // self.batch_size
    assert self.batch_size < labels.size, (self.batch_size, labels.size)

    self.randomize()
    self._set_split()
    self._describe()

  def randomize(self):
    """Re-arrange images, labels based on train and valid split, i.e.
    images, labels associated with some tracks appear only in train
    (they forms the first part of new self.images, self.labels);
    images, labels associated with other tracks appear only in valid
    (they forms the second part of new self.images, self.labels),.
    """
    x_all = self.records.image
    y_all = self.records.label
    tracks = self.records.track
    x_train, y_train, tracks_train, x_valid, y_valid, tracks_valid = ([] for _ in range(6))
    num_classes = np.unique(self.records.label).size
    for cls in range(num_classes):
      # Select all images and tracks from a class.
      x_c = x_all[y_all == cls]
      tracks_c = tracks[y_all == cls]
      # Randomize tracks.
      unique_tracks = np.unique(tracks_c)
      perm = np.random.permutation(unique_tracks)

      # num of tracks only appear in test.
      num_tracks_train = int(unique_tracks.size * self.train_ratio)
      # first num_tracks_test tracks only appear in train.
      perm_tracks_train = perm[:num_tracks_train]
      # rest of tracks only appear in valid.
      perm_tracks_valid = perm[num_tracks_train:]

      # Split train/valid and test based on tracks_train, perm_test and save.
      for track in perm_tracks_train:
        if len(x_train) == 0:
          x_train = x_c[tracks_c == track]
          y_train = np.repeat(cls, len(x_c[tracks_c == track]))
          tracks_train = tracks_c[tracks_c == track]
        else:
          x_train = np.concatenate((x_train, x_c[tracks_c == track]))
          y_train = np.concatenate((y_train, np.repeat(cls, len(x_c[tracks_c == track]))))
          tracks_train = np.concatenate((tracks_train, tracks_c[tracks_c == track]))
      for track in perm_tracks_valid:
        if len(x_valid) == 0:
          x_valid = x_c[tracks_c == track]
          y_valid = np.repeat(cls, len(x_c[tracks_c == track]))
          tracks_valid = tracks_c[tracks_c == track]
        else:
          x_valid = np.concatenate((x_valid, x_c[tracks_c == track]))
          y_valid = np.concatenate((y_valid, np.repeat(cls, len(x_c[tracks_c == track]))))
          tracks_valid = np.concatenate((tracks_valid, tracks_c[tracks_c == track]))

    # Randomize train and valid sets.
    perm_train = np.random.permutation(y_train.size)
    x_train = x_train[perm_train]
    y_train = y_train[perm_train]
    tracks_train = tracks_train[perm_train]
    perm_valid = np.random.permutation(y_valid.size)
    x_valid = x_valid[perm_valid]
    y_valid = y_valid[perm_valid]
    tracks_valid = tracks_valid[perm_valid]

    # Concatenate train and valid.
    self.records.image = np.concatenate((x_train, x_valid))
    self.records.label = np.concatenate((y_train, y_valid))
    self.records.track = np.concatenate((tracks_train, tracks_valid))

    # Set start of valid batches (used in _set_split) to be end of train data.
    self.valid_start = y_train.size

      # # Set split.
      # # Train
      # self.train_batches = int(self.batches * self.train_ratio)
      # self.train_start = 0
      # self.train_end = self.train_start + self.train_batches * self.batch_size
      # # Validate
      # self.valid_batches = self.batches - self.train_batches
      # self.valid_start = y_train.size
      # self.valid_end = self.valid_start + self.valid_batches * self.batch_size

  def _set_split(self):
    """Set train and validate start end points based on ratio."""
    # Train
    self.train_batches = int(self.batches * self.train_ratio)
    self.train_start = 0
    self.train_end = self.train_start + self.train_batches * self.batch_size

    # Validate
    self.valid_batches = self.batches - self.train_batches
    # self.valid_start = self.train_end # not the right valid_start. set in self.randomize
    self.valid_end = self.valid_start + self.valid_batches * self.batch_size

  def _describe(self):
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

  def gen(self, from_train=True, as_tuple=True, batch_size=None):
    # -> Iterator[Union[Tuple[np.ndarray, np.ndarray], List[np.ndarray]]]:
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
        tup = self.records.image[batch], self.records.label[batch], self.records.track[batch]
        yield tup if as_tuple else list(tup)

  def train(self, as_tuple=True, batch_size=None):
    """Wrapper around gen with from_train=True."""
    return self.gen(from_train=True, as_tuple=as_tuple, batch_size=batch_size)

  def valid(self, as_tuple=True, batch_size=None):
    """Wrapper around gen with from_train=False."""
    return self.gen(from_train=False, as_tuple=as_tuple, batch_size=batch_size)
