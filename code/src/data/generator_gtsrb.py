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

import data.set_gtsrb # for MAX_TRAIN_RATIO
import data.generator # for base class with part.Foo

DEBUG = True

def make_names(labels, tracks):
  """Make images names from insequence lists of class and track."""
  names = np.empty(labels.size, dtype='<U11') # 'c99t99f99' class, track, frame
  name_fmt = 'c{:0>2d}_t{:0>2d}_f{:0>2d}'

  last_track = -1
  frame = -1
  for i, (label, track) in enumerate(zip(labels, tracks)):
    frame = frame + 1 if last_track == track else 0
    names[i] = name_fmt.format(label, track, frame)
    last_track = track
  return names

class GenFactory(data.generator.GenFactoryBase):
  """
  Create generators that return data for train or validation.
  We use the same size of batch for train and validate, though not necessary.

  Ids, ints, are assigned 0.. to images in order by class, track, image.
  Labels are ints.
  Tracks are ints.
  Image values are whatever it is in provided arrays.

  Constructor neither splits nor randomizes.
  """

  def __init__(self, images: np.ndarray, labels: np.ndarray,
               tracks: np.ndarray,
               rec_dtype: List,
               batch_size: int = 128):
    """Save data.
    args:
      images: array of images in format desired, e.g. [-0.5, 0.5] or [0, 255]
      labels: array of int labels
      tracks: split images, labels to train and valid based on track ids.
              images & labels corresponding to MAX_TRAIN_RATIO tracks in train.
              images & labels corresponding to 1-MAX_TRAIN_RATIO tracks in valid

      batch_size & max_train_ratio may cause orphaned data at end of epoch.
    """
    # Assert inputs: hard labels, images and labels same length.
    assert images.shape[1] == images.shape[2], ('not squares', images.shape)
    assert len(labels.shape) == 1, ('not hard labels', labels.shape)
    assert len(labels) == len(images), ('not same', len(labels), len(images))

    self.train_ratio = data.set_gtsrb.MAX_TRAIN_RATIO

    # Save shape, num_labels. Log.
    self.shape = images.shape[1:] # (48, 48, 3)
    self.num_labels = np.unique(labels).size
    print('GenFactory: Image shape: {}, num labels {}'.format(
      self.shape, self.num_labels))

    # Save other meta info.
    self.batch_size = batch_size

    # Record array for data: ids, labels, tracks, images.
    self.rec_dtype = rec_dtype
    self.records = np.rec.fromarrays(
      [np.arange(labels.size), labels, tracks,
       make_names(labels, tracks),
       images,],
      dtype=self.rec_dtype)

  def split_and_randomize(self, perm: np.ndarray = None,
                          valid_start: int = None):
    """
    Re-arrange images, labels based on train & valid split, i.e.
    images, labels corresponding to some track ids appear only in train
    form first part of new self.images, self.labels;
    images, labels corresponding to other track ids appear only in valid
    form second part of new self.images, self.labels.
    """
    # Put record array in order by image id, as that is basis for permutation
    self.records.sort(order='id')

    # Boolean array for what will be train, initilized to all False.
    in_trainset = np.zeros(self.records.track.shape, dtype=bool)

    # If perm and valid_start, check agree with ratio
    if perm is not None:
      assert valid_start, ('need valid_start if give a permutation')
      #assert abs(valid_start / perm.size - float(self.train_ration)) < .05, (
      #  'valid start and ration do not agree')

    # If no permutation, create perm and valid_start
    else:
      for cls in range(self.num_labels):

        # Track where current class starts
        if cls == 0:
          first_track_c = 0
        else:
          first_track_c += len(track_c)

        # Select all track records from current class.
        track_c = self.records.track[self.records.trueLab == cls]

        # Pick first ratio of track numbers for train, after randomizing
        perm_of_tracks = np.random.permutation(np.unique(track_c))
        num_tracks_train = int(perm_of_tracks.size * self.train_ratio) # floored
        track_train = perm_of_tracks[:num_tracks_train]

        # For each track number in track_train, mark as in train set
        track_bool_c = np.isin(track_c, track_train)
        in_trainset[first_track_c : first_track_c + len(track_c)] = track_bool_c

      # Retrieve ids for train and valid
      id_train = self.records.id[in_trainset]
      id_valid = self.records.id[np.invert(in_trainset)]

      # Randomize order of ids within train and validation
      id_train = id_train[np.random.permutation(id_train.size)]
      id_valid = id_valid[np.random.permutation(id_valid.size)]

      # Create perm with trains followed by valid
      perm = np.concatenate((id_train, id_valid))
      valid_start = id_train.size

    # Using perm, split into train and validation, on id, on sorted records
    self.records = self.records[perm]

    # Set start/end of train/valid and batch sizes
    self.train_start = 0
    self.train_end = valid_start

    self.valid_start = valid_start
    self.valid_end = self.records.size

    self.train_batches = int((self.train_end - self.train_start)
                             / self.batch_size)
    self.valid_batches = int((self.valid_end - self.valid_start)
                             / self.batch_size)

    # Log
    self._describe()

  def _describe(self):
    """Print details of data for record of training."""
    batch_size = self.batch_size

    train = self.train_end - self.train_start
    valid = self.valid_end - self.valid_start
    all = train + valid

    batches = int(self.records.size / batch_size)

    all_extra = all - batches * batch_size
    train_extra = train - self.train_batches * batch_size
    valid_extra = valid - self.valid_batches * batch_size

    print('GenFactory: batch size {}, train ratio {:4.2f}'.format(
      batch_size, train / all))
    for (name, elem, bat, extra) in [
        ('All', all, batches, all_extra),
        ('Train', train, self.train_batches, train_extra),
        ('Valid', valid, self.valid_batches, valid_extra),
      ]:
      print('  {name:<20}  {elem:>7,d} elements, {bat:>5,d} batches,'
            ' extra {extra:>3d}.'.format(
              name=name, elem=elem, bat=bat, extra=extra), flush=True)

  def get_names(self, part_slice: slice):
    """Return numpy record array of [name]"""
    return self.records.name[part_slice]

  def get_data(self, part_slice: slice):
    """Return numpy record array of [id, name, trueLab, track, image]"""
    return self.records[part_slice]

  def get_gen(self, part_slice: slice, as_tuple: bool=True,
              batch_size=None):
    # -> Iterator[Union[Tuple[np.ndarray, np.ndarray], List[np.ndarray]]]:
    """Flow batches as (img, lab) or [img, lab].

    Lose any end partial batch."""
    step = batch_size or self.batch_size

    # Loop infinitely, yielding batches of data, +1 so miss if would fall short
    # image and label (no track...)
    d_count = 0
    while True:
      for cur in range(part_slice.start, part_slice.stop - step + 1, step):
        # Yield batch
        batch = slice(cur, cur+step)
        tup = (self.records.image[batch], self.records.trueLab[batch])
        yield tup if as_tuple else list(tup)

  def train(self, as_tuple=True, batch_size=None):
    """Wrapper around gen with from_train=True."""
    return self.gen(from_train=True, as_tuple=as_tuple, batch_size=batch_size)

  def valid(self, as_tuple=True, batch_size=None):
    """Wrapper around gen with from_train=False."""
    return self.gen(from_train=False, as_tuple=as_tuple, batch_size=batch_size)
