## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>,
##                     Xinyu Liu <xinyuliu@berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Generate randomized training, validation datasets from GTSRB training data.
"""

from typing import List

import numpy as np

class GenFactory(object):
  """
  Create generators that return data for train or validation.
  We use the same size of batch for train and validate, though not necessary.
  Image values are whatever it is in provided arrays.
  Labels are ints.
  Tracks are ints.

  Does randomize and split together and in constructor as intimately linked.
  """

  def __init__(self, images: np.ndarray, labels: np.ndarray,
               tracks: np.ndarray,
               rec_dtype: List,
               batch_size: int = 128,
               train_ratio: float = 0.9):
    """Save data.
    args:
      images: array of images in format desired, e.g. [-0.5, 0.5] or [0, 255]
      labels: array of int labels
      tracks: split images, labels to train and valid based on track ids.
              images & labels corresponding to train_ratio tracks in train.
              images & labels corresponding to 1-train_ratio tracks in valid.
      batch_size & train_ratio may cause orphaned data at end of epoch.
    """
    # Assert inputs: hard labels, images and labels same length.
    assert images.shape[1] == images.shape[2], ('not squares', images.shape)
    assert len(labels.shape) == 1, ('not hard labels', labels.shape)
    assert len(labels) == len(images), ('not same', len(labels), len(images))

    # Save shape, num_labels. Log.
    self.shape = images.shape[1:] # (48, 48, 3)
    self.num_labels = np.unique(labels).size
    print('GenFactory: Image shape: {}, num labels {}'.format(
      self.shape, self.num_labels))

    # Save other meta info.
    self.batch_size = batch_size
    self.train_ratio = train_ratio

    # Record array for data: Save ids, labels, tracks, images.
    self.rec_dtype = rec_dtype
    self.records = np.rec.fromarrays(
      [np.arange(labels.size), labels, tracks, images,],
      dtype=self.rec_dtype)

    # Calculate number of batches.
    self.batches = labels.size // self.batch_size
    assert self.batch_size < labels.size, (self.batch_size, labels.size)

    self.randomize_and_split()
    self._describe()

  def randomize_and_split(self):
    """
    Re-arrange images, labels based on train & valid split, i.e.
    images, labels corresponding to some track ids appear only in train
    form first part of new self.images, self.labels;
    images, labels corresponding to other track ids appear only in valid
    form second part of new self.images, self.labels.
    """
    labels = self.records.label
    tracks = self.records.track
    images = self.records.image
    (x_train, y_train, track_train,
     x_valid, y_valid, track_valid) = ([] for _ in range(6))
    # Allocate boolean array, initilize to all False.
    track_bool = np.zeros(tracks.shape, dtype=bool)

    for cls in range(self.num_labels):
      # Indexer of 1st track id in each class.
      if not cls:
        first_track_c = 0
      else:
        first_track_c += len(track_c)

      # Select all images and tracks from a class.
      _x_c = images[labels == cls]
      track_c = tracks[labels == cls]

      # Randomize tracks.
      num_tracks = np.unique(track_c)
      perm = np.random.permutation(num_tracks)
      # num of tracks only in train.
      num_tracks_train = int(num_tracks.size * self.train_ratio)
      # first num_tracks_train track ids only in train.
      perm_track_train = perm[:num_tracks_train]
      # rest of track ids only in valid.
      # perm_track_valid = perm[num_tracks_train:]

      # For each track id in track_train, set boolean array to True.
      track_bool_c = np.isin(track_c, perm_track_train)
      track_bool[first_track_c : first_track_c + len(track_c)] = track_bool_c

    # Split train and valid.
    x_train = images[track_bool]
    y_train = labels[track_bool]
    track_train = tracks[track_bool]

    x_valid = images[np.invert(track_bool)]
    y_valid = labels[np.invert(track_bool)]
    track_valid = tracks[np.invert(track_bool)]

    # Randomize train and valid sets.
    # TODO BUG do IDs
    perm_train = np.random.permutation(y_train.size)
    x_train = x_train[perm_train]
    y_train = y_train[perm_train]
    track_train = track_train[perm_train]

    perm_valid = np.random.permutation(y_valid.size)
    x_valid = x_valid[perm_valid]
    y_valid = y_valid[perm_valid]
    track_valid = track_valid[perm_valid]

    # Concatenate train & valid, then store new image, label, track.
    self.records.image = np.concatenate((x_train, x_valid))
    self.records.label = np.concatenate((y_train, y_valid))
    self.records.track = np.concatenate((track_train, track_valid))

    # Set start of valid batches (used in _set_split) to be end of train data.
    self.valid_start = y_train.size

    # def _set_split(self):
    # """Set train and validate start end points based on ratio."""
    # pylint: disable=attribute-defined-outside-init

    # Train.
    self.train_batches = int(self.batches * self.train_ratio)
    self.train_start = 0
    self.train_end = self.train_start + self.train_batches * self.batch_size

    # Validate. self.valid_start determined in randomize.
    self.valid_batches = self.batches - self.train_batches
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

  def get_data(self, from_train=True):
    """Return numpy record array of [id, label, image]"""

    if from_train:
      start, end = self.train_start, self.train_end
    else:
      start, end = self.valid_start, self.valid_end

    batch = slice(start, end)
    return (self.records.image[batch],
            self.records.label[batch], self.records.track[batch])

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
        tup = (self.records.image[batch],
               self.records.label[batch], self.records.track[batch])
        yield tup if as_tuple else list(tup)

  def train(self, as_tuple=True, batch_size=None):
    """Wrapper around gen with from_train=True."""
    return self.gen(from_train=True, as_tuple=as_tuple, batch_size=batch_size)

  def valid(self, as_tuple=True, batch_size=None):
    """Wrapper around gen with from_train=False."""
    return self.gen(from_train=False, as_tuple=as_tuple, batch_size=batch_size)
