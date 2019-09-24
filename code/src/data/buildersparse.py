## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Datasets provide ((image, sparse), label)."""

from typing import Tuple

import numpy as np
import tensorflow as tf
import tensorflow.data.experimental  # unbatch
from tensorflow.data import Dataset
import tensorflow_datasets as tfds # for classes used in info

from . import util # for mask_array
from . import DEFAULT_BATCH_SZ
from .buildersave import DatasetBuilderSave

DEFAULT_OCCLUDE: int = 6
DTYPE_SPARSE = np.float32

class DatasetBuilderSparse(DatasetBuilderSave):
  """
  Datasets provide ((image, sparse), label).

  Adds extra args to as_dataset(). No constructor changes.

  # BUG: .info shape is no longer correct, as missing sparse array.
  """
  def __init__(self, cfg: dict, **kwargs):
    """Pass args to super class."""
    super().__init__(cfg, **kwargs)
    shape = self.info.features['image'].shape
    self._info.features['image'] = (
      tfds.features.Tensor(shape=self._x_train.shape[1:],
                           dtype=self._x_train.dtype),
      tfds.features.Tensor(shape=self._x_train.shape[1:3] + (1,),
                           dtype=DTYPE_SPARSE),
      )


  def as_dataset(self,
                 rep: int,  # to parent
                 batch_size: int, # Defalting leads to batch count confusion
                 augment: bool = True,  # to parent
                 occlude_size: int = DEFAULT_OCCLUDE,
                 occlude_corner: Tuple[int, int] = None,
                 train_occlude: bool = True,
                 eval_occlude: bool = False, # also test_occlude
                 ):
    """Return train, eval/test with random occluded or all ones sparse.

    Args:
      - occlude_corner: (row, col) to fix occlude at, else random spots
      - train/eval_occlude: whether each should have real occlude or just ones
    """

    def gen_occlude(cache_size: int = 64):
      """Yield random sparsity mask arrays.

      args: Shape is (rows, cols, channels)
      """
      # Occlude masks, with propper occlude size
      masks = util.mask_array(shape_sparse, occlude_size,
                              dtype=DTYPE_SPARSE)
      rows, cols = masks.shape[:2]

      # Yield occlude mask (fixed or random)
      if occlude_corner is not None:
        # Check fixed corner is valid
        np.testing.assert_array_less([-1, -1], occlude_corner)
        np.testing.assert_array_less(occlude_corner, [rows, cols])
        # Yield that occlude always
        while True:
          row, col = occlude_corner
          yield masks[row, col]
      else:
        while True:
          # Random coords for occlude corner
          coords = np.random.rand(cache_size, 2)   # 0..1, floats
          coords = np.floor(coords * np.array([[rows, cols]]))#0..rows-1, floats
          coords = coords.astype(np.int32)  # 0..rows-1, ints

          # Yield from random coords
          for row, col in coords:
            yield masks[row, col]

    shape_sparse = self.info.features['image'][1].shape

    # Parent datasets
    datasets = super().as_dataset(rep, batch_size, augment)

    # Sparse random, dataset
    sparse_rand = (Dataset.from_generator(
      gen_occlude,
      DTYPE_SPARSE,
      output_shapes=tf.TensorShape(list(shape_sparse)))
                   .batch(batch_size, drop_remainder=True))

    # Sparse ones, dataset
    ones = np.ones((1,) + shape_sparse, dtype=DTYPE_SPARSE)
    sparse_ones = (Dataset.from_tensor_slices(ones)
                   .repeat()
                   .batch(batch_size, drop_remainder=True))

    # Op: to splice in sparse
    splice_spa_in = (  # splice sparse batches in.
      lambda is_ls, sparses: ((is_ls[0], sparses), is_ls[1]))
    mask_sparse = (lambda i_s, lab: ((i_s[0] * i_s[1], i_s[1]), lab))

    # Splice in sparse
    for name, rand in [('train', train_occlude), ('validation', eval_occlude),
                       ('test', eval_occlude)]:
      ds = (Dataset.zip((datasets[name],
                        sparse_rand if rand else sparse_ones))
            .map(splice_spa_in))
      # Unbatch (based on tf version)
      if tf.__version__ == '1.15.0-rc1':
        ds = ds.unbatch() # v1.15
      else:
        ds = ds.apply(tensorflow.data.experimental.unbatch())  # v1.14
      # Add sparse
      datasets[name] = (ds
        .map(mask_sparse)
        .batch(batch_size, drop_remainder=True)
      )

    return datasets
