## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""TFDS like API: with data augmenation, train/valid permutations, fixed ids.

The is the OLD method. Shifting to the builder_tfds version.

Constructor runs:
  - _download_and_prepare, as we need the data to know sizes
  - _random_reps

Usage:
```
builder = DatasetBuilder(
  SimpleNamespace(dataset='mnist', data_reps=5, data_seeds=[0, 1, 2, 3, 4],
                  train_ratio: 0.9))
info = builder.info
for rep in range(reps):
  dsets = builder.as_dataset(rep=rep, batch_size=16, augmunt=False)
  ...
```

TODO add reps: int to info?
TODO add access as ndarry for attack probing
"""

from collections import namedtuple
import os
from types import SimpleNamespace
from typing import Dict, Tuple

import numpy as np
import pandas as pd # read csv or save DataFrame rep file
import tensorflow as tf
from tensorflow import data
from tensorflow.keras.preprocessing.image import ImageDataGenerator # to augment
from tensorflow.compat.v1.data.experimental import cardinality

from . import SETS

DEFAULT_TRAIN_RATIO: float = 0.9
"""Train ratio used. Split is at floor of this ratio."""


DTYPE_IMG = np.float32
DTYPE_LAB = np.int64   # as that is dtype of features.ClassLabel

class DatasetBuilder(object):
  """
  TFDS like API. Pixels 0.0-1.0, Fixed ids, premutations, train data augmenting.

  Addresses:
   - TFDS not order data constistent if regenerate. So image #Foo is meaningless
   - Data augment at numpy stage seems easiest. And possible for small dataset.

  Args:
  - cfg.dataset : str - Name of dataset e.g. 'mnist'
  - cfg.data_reps : int - Number of train/validation permutations to create
  - cfg.data_seeds : List[int] - Seed for numpy for each reps permutation
  - cfg.train_ratio : float : Ratio of train/validation used for training

  No re-optimized storage of images to disk. Just loaded into RAM numpy array.

  'Splits' will need storing indexes, to disk.

  Goal is limiting functionality to what TFDS does, only augmented as needed.

  Not *really* sure TFDS splits would not sufice, but solid indexes is cleaner.
  """
  def __init__(self,
               dataset_name: str,
               image_size: int,
               cfg: SimpleNamespace):
    """Name and cfg defines: data_seeds. Ignores image_size."""
    del image_size
    self.name: str = dataset_name
    self.train_ratio: float = cfg.train_ratio
    self.data_seeds = cfg.data_seeds   # to print with config details for record
    # Data, from download_and_prepare
    self._x_train, self._y_train = None, None
    self._x_test, self._y_test = None, None
    self._info = None
    # Random index permutations
    self.rep_idxs = None

    self._download_and_prepare()
    self._random_reps(cfg.data_reps)

  def _download_and_prepare(self):
    """Load images from keras.datasets, fix up shapes, keep as numpy arrays."""
    # Load numpy arrays
    (x_train, y_train), (x_test, y_test) = (
      SETS[self.name].dataset.load_data())

    # Fixup dataset shapes
    # Grayscale channel axis
    if x_train.ndim == 3:
      x_train = x_train[..., tf.newaxis]
      x_test = x_test[..., tf.newaxis]
    # Cifar labels squeeze
    if self.name == 'cifar10':
      y_train = np.squeeze(y_train)
      y_test = np.squeeze(y_test)

    # Keep as numpy arrays, 0.0 ... 1.0, astypes
    self._x_train = (x_train / 255.0).astype(DTYPE_IMG)
    self._y_train = y_train.astype(DTYPE_LAB)
    self._x_test = (x_test / 255.0).astype(DTYPE_IMG)
    self._y_test = y_test.astype(DTYPE_LAB)

  def _random_reps(self, reps: int):
    """Create random index permutations for each rep."""
    def permute_indexes(rep):
      np.random.seed(self.data_seeds[rep])
      return np.random.permutation(self._x_train.shape[0])
    self.rep_idxs = [permute_indexes(rep) for rep in range(reps)]

  @property
  def info(self):
    """Info, but only after download_and_prepare"""
    if not self._info:
      split_idx = int(self._y_train.size * self.train_ratio)
      self._info = SimpleNamespace(
        features={# could be tfds.Tensor and ClassLabel but avoiding depend
          'image': SimpleNamespace(shape=self._x_train.shape[1:],
                                   dtype=DTYPE_IMG),
          'label': SimpleNamespace(shape=(),
                                   dtype=tf.int64,
                                   num_classes=self._y_train.max()+1),
          },
        splits={
          'train' : SimpleNamespace(num_examples=split_idx),
          'validation' : SimpleNamespace(
            num_examples=self._y_train.size - split_idx),
          'test' : SimpleNamespace(num_examples=self._y_test.size)
          }
      )
    return self._info

  def as_data(self, rep: int = 0) -> Dict[str, Tuple[np.array, np.array]]:
    """Get data as numpy arrays. Dict: train/validation/test, (image, label)."""
    Part = namedtuple('Part', ['image', 'trueLab'])
    # Repetition permutation, and split size
    idxs = self.rep_idxs[rep]
    perm_x = self._x_train[idxs]
    perm_y = self._y_train[idxs]
    split = self.info.splits['train'].num_examples

    # Dict of splits and test
    return {'train' : Part(perm_x[:split], perm_y[:split]),
            'validation' : Part(perm_x[split:], perm_y[split:]),
            'test' : Part(self._x_test, self._y_test)}

  def as_dataset(self, rep: int,
                 batch_size: int, # Defalting leads to batch count confusion
                 data_gen_args: dict = None,
                 preproc = None):
    """Repetition as train/validation/test dataset batches. Augment train.

    * Train is always shuffled and repeated:
      * If data_gen_args is not None, adding:
        - repeat() is redundant, as train dataset will never end.
        - shuffle() is redundant, as ImageDataGenerator does already.
      * If data_gen_args is None, we shuffle and repeat to make API consistent.
    * Any partial last batch is dropped.
    """
    del preproc # Unused. Already floats. Feature in newer version only.
    print('DatasetBuilder: as_dataset: augment = ', data_gen_args)
    raw = self.as_data(rep=rep)
    ret = {}

    # Train
    if data_gen_args:
      # Create dataset with DataGenerator
      train_gen = ImageDataGenerator(dtype=self._x_train.dtype, **data_gen_args)
      feat = self.info.features
      end_full_batches = (raw['train'][1].size // batch_size) * batch_size
      ret['train'] = data.Dataset.from_generator(
        lambda: train_gen.flow(raw['train'].image[:end_full_batches],
                               raw['train'].trueLab[:end_full_batches],
                               batch_size=batch_size),
        (feat['image'].dtype, feat['label'].dtype),
        ((batch_size,) + feat['image'].shape,
         (batch_size,) + feat['label'].shape)
        )
    else:
      # Create from tensor slices
      ret['train'] = (data.Dataset.from_tensor_slices(
        (raw['train'].image, raw['train'].trueLab))
                      .shuffle(raw['train'][1].size)
                      #.repeat()
                      .batch(batch_size, drop_remainder=True))

    # Validation/Test from tensor slices
    for split in ['validation', 'test']:
      ret[split] = data.Dataset.from_tensor_slices(
        (raw[split].image, raw[split].trueLab)).batch(batch_size,
                                                      drop_remainder=True)
    return ret

  def num_batches(self, batch_size):
    """Return training examples // batch_size."""
    return self.info.splits['train'].num_examples // batch_size

  def _restore_rep_idxs(self, rep_path):
    """Restore repetition indexes from store."""
    # If save file exists, use its reps to replace those created by parent.
    if os.path.isfile(rep_path):
      loaded = np.transpose(pd.read_csv(rep_path).to_numpy())
      # Check requested reps are present in loaded reps
      if len(loaded) < len(self.rep_idxs):
        raise ValueError(
          'reps asked ({}) are more than reps stored earlier ({})'.format(
            len(self.rep_idxs), len(loaded)))
      self.rep_idxs = loaded
    else:
      raise ValueError('existing claimed, but not at {}'.format(rep_path))

  def _save_rep_idxs(self, rep_path):
    """Save repetition indexes to store."""
    pd.DataFrame(np.transpose(self.rep_idxs)).to_csv(rep_path, index=False)
    self._save_config() # pylint: disable=no-member # child has it


  def __repr__(self):
    rep = (self.__class__.__qualname__ + '\n'
           f' dataset: {self.name}, train ratio: {self.train_ratio}\n')

    # Raw data
    raw = (' raw data:\n'
           '  train: {} {}\n'
           '  test: {} {}\n'
           ' info:\n'
           '   features: {}\n'
           '   splits: {}\n')
    if self._x_train is None:
      rep += raw.format('', '', '', '', '', '')
    else:
      rep += raw.format(self._x_train.shape, self._y_train.shape,
                        self._x_test.shape, self._y_test.shape,
                        self.info.features, self.info.splits)

    # Premutations
    perm = ' perm: type: {}, length: {}\n'
    if self.rep_idxs is None:
      rep += perm.format('', '')
    else:
      rep += perm.format(type(self.rep_idxs), len(self.rep_idxs))
      # Shape, min, max, first 10 of each permutation
      for i, idxs in enumerate(self.rep_idxs):
        rep += (
          f'  {i}: shape {idxs.shape}, min: {min(idxs)}, max: {max(idxs)}'
          f', first 10: {idxs[:10]}\n')
      rep += ' Example datasets with batch size 32:\n'
      data_sets = self.as_dataset(rep=0, batch_size=32)
      for name in ['train', 'validation', 'test']:
        rep += (f'  {name}: \n'
                f'    {str(data_sets[name])}\n'
                f'    cardinality: {cardinality(data_sets[name])}\n')
    return rep
