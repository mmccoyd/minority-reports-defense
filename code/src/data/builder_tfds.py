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

import tensorflow as tf
import tensorflow_datasets as tfds

IMG_SIZE = int(128 * 1.1) # Images sized SIZE x SIZE (norm 224x224 from 256x256)
SHUFFLE_BUFFER_SIZE = 128

class DatasetBuilder(object):

  def __init__(self, cfg: SimpleNamespace):
    self.name: str = cfg.dataset
    self.img_size = IMG_SIZE

    self._data_dict, self.info = tfds.load(
      #'imagenette/320px-v2',
      'imagenette/full-size-v2',
      with_info=True,
      as_supervised=True,
    )

    self.train = self._data_dict['train'].map(self._format_image)
    self.validation = self._data_dict['validation'].map(self._format_image)

  def _format_image(self, image, label):
    """Make [-1, 1]. Center crop to largest square. Resize down."""
    # to [-1, 1]
    image = tf.cast(image, tf.float32)
    image = image/255
    image -= [0.485, 0.456, 0.406]
    image /= [0.229, 0.224, 0.225]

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
    image = tf.image.resize(image, (self.img_size, self.img_size))

    return image, label

  def num_batches(self, batch_size):
    """Return training examples // batch_size."""
    return self.info.splits['train'].num_examples // batch_size

  def as_dataset(self, rep: int,
                 batch_size: int, # Defaulting leads to batch count confusion
                 data_gen_args: dict = None):
    del rep, data_gen_args

    train_batches = (self.train
                     .shuffle(SHUFFLE_BUFFER_SIZE)
                     .batch(batch_size)
                     .prefetch(1) # was GPU OOM for imagenette
    )
    validation_batches = self.validation.batch(batch_size).prefetch(1)

    ret = {'train': train_batches,
           'validation': validation_batches}
    return ret

  def _restore_rep_idxs(self, rep_path):
    pass

  def _save_rep_idxs(self, rep_path):
    pass

  def __repr__(self):
    rep = (self.__class__.__qualname__ + '\n'
           f' dataset: {self.name}\n')
    rep += f"{self._data_dict}\n"

    info = self.info
    rep += f" TFDS info:\n"
    rep += f"  name: {info.name}\n"
    rep += f"  version: {info.version}\n"
    rep += f"  features: {info.features}\n"
    rep += f"  splits: {info.splits}\n"

    return rep
