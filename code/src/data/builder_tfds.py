## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""TFDS like API: with data augmenation, train/valid permutations, base on TFDS.

Constructor runs:
  - _download_and_prepare, as we need the data to know sizes

Usage:
```
builder = DatasetBuilder(SimpleNamespace(dataset='imagenette'))
info = builder.info
for rep in range(reps):
  dsets = builder.as_dataset(rep=rep, batch_size=16)
  ...
```

"""

from types import SimpleNamespace

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow.data.experimental import AUTOTUNE

DS_OPTIONS = tf.data.Options()
DS_OPTIONS.experimental_optimization.apply_default_optimizations = True
DS_OPTIONS.experimental_optimization.map_parallelization = True

SHUFFLE_BUFFER_SIZE = 128

@tf.function
def op_float(image: np.ndarray, label):
  """Convert to float [0..1]."""
  image = tf.cast(image, tf.float32)
  image = image / 255
  return image, label

def _get_label(image, label):
  del image
  return label

class DatasetBuilder(object):
  """TFDS like access to data with data augmentation."""
  def __init__(self,
               dataset_name: str,
               image_size: int,
               _cfg: SimpleNamespace):
    self.name: str = dataset_name
    self.image_size = image_size

    if self.name == 'imagenette':
      self.name = 'imagenette/full-size-v2'

    # Get datasets
    self._data_dict, self.info = tfds.load(self.name,
                                           with_info=True,
                                           as_supervised=True)
    # Update .info to size we will create
    channels = self.info.features['image'].shape[2]
    self.info.features['image'].set_shape((
      self.image_size, self.image_size, channels))
    # Set optimizations
    for name in self._data_dict.keys():
      self._data_dict[name] = self._data_dict[name].with_options(DS_OPTIONS)

  def _square_image(self, image, label):
    """Center crop to largest square. Resize down."""
    # Center crop to largest square
    shape = tf.shape(image)
    height, width = shape[0], shape[1]
    if height < width:
      smaller = height
      offset_height = 0
      offset_width = (width - height) // 2
    else:
      smaller = width
      offset_height = (height - width) // 2
      offset_width = 0
    image = tf.image.crop_to_bounding_box(
        image, offset_height, offset_width, smaller, smaller)

    # Resize
    image = tf.image.resize(image, (self.image_size, self.image_size))

    return image, label

  def labels_val_as_iter(self, rep: int):
    """Return labels of the validation data."""
    del rep # Unused
    return tfds.as_numpy(self._data_dict['validation'].map(_get_label))

  def num_batches(self, batch_size):
    """Return training examples // batch_size."""
    return self.info.splits['train'].num_examples // batch_size

  def as_dataset(self, rep: int,
                 batch_size: int, # Defaulting leads to batch count confusion
                 preproc): # preprocess_function: (img, lab) -> (img, lab)
    """Args: preproc: func does needed data value shifts and normalization"""
    del rep

    # Return batches
    return {
      'train': (
        self._data_dict['train']
        .map(preproc, num_parallel_calls=AUTOTUNE)
        .map(self._square_image, num_parallel_calls=AUTOTUNE)
        .cache()
        .shuffle(SHUFFLE_BUFFER_SIZE)
        .batch(batch_size)
        .prefetch(AUTOTUNE)
      ),
      'validation': (
        self._data_dict['validation']# MNIST has test, Imagenette has validation
        .map(preproc, num_parallel_calls=AUTOTUNE)
        .map(self._square_image, num_parallel_calls=AUTOTUNE)
        .batch(batch_size)
        .cache()
        .prefetch(AUTOTUNE)
      )
    }

  def _restore_rep_idxs(self, rep_path):
    pass

  def _save_rep_idxs(self, rep_path):
    pass

  def _raw_as_dataset(self):
    """Raw data from source for debuging preprocessing."""
    return {'train': self._data_dict['train'],
            'validation': self._data_dict['validation']}

  def _float_as_dataset(self):
    """Raw data from source for debuging preprocessing."""
    return {'train': self._data_dict['train'].map(op_float),
            'validation': self._data_dict['validation'].map(op_float)}

  #def _square_as_dataset(self):
  #  """Raw data from source for debuging preprocessing."""
  #  return {
  #    'train': self._data_dict['train'].map(op_float).map(map_it),
  #    'validation': self._data_dict['validation'].map(op_float).map(map_it)
  #  }

  def __repr__(self):
    rep = (self.__class__.__qualname__ + '\n'
           f' dataset: {self.name}\n')
    rep += f"{self._data_dict}\n"

    info = self.info
    rep += " TFDS info:\n"
    rep += f"  name: {info.name}\n"
    rep += f"  version: {info.version}\n"
    rep += f"  features: {info.features}\n"
    rep += f"  splits: {info.splits}\n"
    rep += f"  produced image_size: {self.image_size}\n"

    return rep
