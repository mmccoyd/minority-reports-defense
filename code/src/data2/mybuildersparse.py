## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Wrap mybuilder to return sparse array with image."""

import numpy as np
import tensorflow as tf
from tensorflow.data import Dataset

from data2.mybuilder2 import DatasetBuilder, DEFAULT_BATCH_SZ
import data.util



class DatasetBuilderSparse(DatasetBuilder):
  """
  Wrap DatasetBuilder to return ((img, sparse), label).

  # BUG: .info shape is no longer correct if return sparse.
  """
  def __init__(self, name, **kwargs):
    """Pass args to super class."""
    super(self.__class__, self).__init__(name, **kwargs)


  def as_dataset(self, rep: int = 0,
                 batch_size: int = DEFAULT_BATCH_SZ,
                 augment: bool = True,
                 ):
    """Return train with random sparse, validation and test with ones spares."""

    def gen_occlude(cache_size: int = 64):
      """Yield random sparsity mask arrays.

      args: Shape is (rows, cols, channels)"""
      # Masks with propper occlude size
      masks = data.util.mask_array(shape, occlude_size)
      rows, cols = masks.shape[:2]

      while True:
        # Random coords for occlude corner
        coords = np.random.rand(cache_size, 2)   # 0..1, floats
        coords = np.floor(coords * np.array([[rows, cols]]))#0..rows-1, floats
        coords = coords.astype(np.int32)  # 0..rows-1, ints

        # Yield from coords
        for row, col in coords:
          yield masks[row, col]

    # Context for generating masks
    shape = self.info.features['image'].shape
    occlude_size = 6

    # Datasets from parent
    datasets = super().as_dataset(rep, batch_size, augment)

    # Op to splice in sparse
    splice_spa_in = (  # splice sparse batches in.
      lambda imgs_labs, sparses: ((imgs_labs[0], sparses), imgs_labs[1]))

    # Splice random sparse into train
    rand_sparse = (Dataset.from_generator(
      gen_occlude,
      tf.float32,
      output_shapes = tf.TensorShape(list(shape[:2] + (1,))))
                   .batch(batch_size, drop_remainder=True))
    datasets['train'] = (Dataset.zip((datasets['train'], rand_sparse))
                        .map(splice_spa_in))

    # Splice ones spares into validation and test
    ones = np.ones((1,) + shape[:-1] + (1,), dtype=np.float32)
    ones_ds = (Dataset.from_tensor_slices(ones)
               .repeat()
               .batch(batch_size, drop_remainder=True))
    for name in ['validation', 'test']:
      datasets[name] = (Dataset.zip((datasets[name], ones_ds))
                        .map(splice_spa_in))

    return {'train' : datasets['train'],
            'validation' : datasets['validation'],
            'test' : datasets['test']}
