## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Datasets provide ((image, sparse), label). Wrap mybuilder2."""

import numpy as np
import tensorflow as tf
from tensorflow.data import Dataset

from data2.mybuilder2 import DatasetBuilder, DEFAULT_BATCH_SZ
import data.util  # for sparse array

DEFAULT_OCCLUDE = 6

class DatasetBuilderSparse(DatasetBuilder):
  """
  Datasets return ((image, sparse), label).

  # BUG: .info shape is no longer correct
  """
  def __init__(self, name, **kwargs):
    """Pass args to super class."""
    super(self.__class__, self).__init__(name, **kwargs)


  def as_dataset(self, rep: int = 0,
                 batch_size: int = DEFAULT_BATCH_SZ,
                 augment: bool = True,
                 occlude_size: int = DEFAULT_OCCLUDE,
                 train_rand: bool = True,
                 eval_rand: bool = False, # also test_rand
                 ):
    """Return train, eval/test with random occluded or all ones sparse."""

    def gen_occlude(cache_size: int = 64):
      """Yield random sparsity mask arrays.

      args: Shape is (rows, cols, channels)
      """
      # Occlude masks, with propper occlude size
      masks = data.util.mask_array(shape, occlude_size)
      rows, cols = masks.shape[:2]

      # Yeild random mask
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

    # Datasets from parent
    datasets = super().as_dataset(rep, batch_size, augment)

    # Sparse random, dataset
    sparse_rand = (Dataset.from_generator(
      gen_occlude,
      tf.float32,
      output_shapes = tf.TensorShape(list(shape[:2] + (1,))))
                   .batch(batch_size, drop_remainder=True))

    # Sparse ones, dataset
    ones = np.ones((1,) + shape[:-1] + (1,), dtype=np.float32)
    sparse_ones = (Dataset.from_tensor_slices(ones)
               .repeat()
               .batch(batch_size, drop_remainder=True))

    # Op to splice in sparse
    splice_spa_in = (  # splice sparse batches in.
      lambda imgs_labs, sparses: ((imgs_labs[0], sparses), imgs_labs[1]))

    # Splice in sparse for train
    datasets['train'] = (
      Dataset.zip((datasets['train'],
                   sparse_rand if train_rand else sparse_ones))
      .map(splice_spa_in))

    # Splice in sparse for validation and test
    for name in ['validation', 'test']:
      datasets[name] = (
        Dataset.zip((datasets[name],
                     sparse_rand if eval_rand else sparse_ones))
        .map(splice_spa_in))

    return datasets
