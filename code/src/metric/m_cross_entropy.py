## Copyright (C) 2017-2018 Won Park <wonpark@berkeley.edu>,
##                         Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Compute a few cross entropy metrics.
"""

import numpy as np

from .base import MetricBase

STICKER_SIZE = 6
DEFAULT_VOTE_SIZE = 3
NUM_LABELS = 10

STAT = ma.median
STAT_NAME = '_median'

class CrossEntropyMetric(MetricBase):
  """
  Return various cross entropy metrics between obscured and full image.

  Class comment gives metric details.
  Here is the details of exactly what it returns. It returns zeros and ones.

  Inherited methods need no comment, as just implementing API.
  """

  def get_metric_names(self):
    return ['cross_ent_median', 'cross_ent_bar']

  def get_metrics(self):
    metrics = np.empty((self.num_images, len(self.get_metric_names()),
                        dtype=np.float16))

    # Get grid
    cross_grid = cross_entropy_grid_softmax(
      self.grid_predictions, DEFAULT_VOTE_SIZE, self.full_predictions)


    # Fake
    metrics[:, 0] = 0.0  # assigning for clarity, each metric in its own column
    metrics[:, 1] = 1.0
    return metrics

def cross_entropy_grid_softmax(grid, vote_size, full_net_preds
                              ) -> np.ndarray:
  """Measure cross entropy between all voting areas and rest of image.

  Predictions grid should be shape (<num_images>, <rows>, <cols>, <labels>)
  Results are shape (<num_images>, <pred rows>, <pred cols>)
  """
  # pylint: disable=too-many-locals

  # Center of vote area 'centers' the sticker
  def obscure_rows(vote_top) -> slice:
    """Rows in a vote area with top left of vote top."""
    return slice(vote_top, vote_top + vote_size)
  def obscure_cols(vote_left) -> slice:
    """Cols in a vote area with top left of vote left."""
    return slice(vote_left, vote_left + vote_size)

  # These two are not really used anymore
  def partial_rows(vote_top) -> Tuple[slice, int]:
    """Rows that partially obscure sticker centered in vote grid."""
    min_ = max(vote_top - floor(vote_size / 2) - STICKER_SIZE, 0)
    max_ = min(vote_top + ceil(vote_size / 2) + STICKER_SIZE, pred_rows)
    return slice(min_, max_), max_ - min_
  def partial_cols(vote_left) -> Tuple[slice, int]:
    """Columns that partially obscure sticker centered in vote grid."""
    min_ = max(vote_left - floor(vote_size / 2) - STICKER_SIZE, 0)
    max_ = min(vote_left + ceil(vote_size / 2) + STICKER_SIZE, pred_cols)
    return slice(min_, max_), max_ - min_

  # Get image shape. Calc number of no sticker pixel and all predictions
  pred_shape = grid.shape
  pred_images, pred_rows, pred_cols, _ = pred_shape

  cross_rows = pred_rows - vote_size + 1
  cross_cols = pred_cols - vote_size + 1

  # Arrays to hold cross entropies
  # Made of disjoint components: no, part, full.
  # Based on how much of sticker is visible. 'All' includes everything.
  no_to_full = np.zeros((pred_shape[0], cross_rows, cross_cols),
                        dtype=np.float16)

  _mask_zeros = np.zeros(pred_shape, dtype=np.bool)
  mask_ones = np.ones(pred_shape, dtype=np.bool)

  grid = ma.asarray(grid)
  # Find cross entropy for each voting grid position
  for row in range(cross_rows):
    # Find rows partially obscured
    obscure_row_slice = obscure_rows(row)
    part_row_slice, num_part_rows = partial_rows(row)
    print('row', row, obscure_row_slice, part_row_slice, num_part_rows)

    for col in range(cross_cols):
      # Find columns partially obscured
      obscure_col_slice = obscure_cols(col)
      part_col_slice, num_part_cols = partial_cols(col)
      print('col', col, obscure_col_slice, part_col_slice, num_part_cols)

      # For obscured. Mask out all but vote area
      obs_mask = mask_ones.copy()
      obs_mask[:, obscure_row_slice, obscure_col_slice, :] = 0
      grid.mask = obs_mask
      obs_stat = STAT(grid, axis=(1, 2))
      assert obs_stat.shape == (pred_images, NUM_LABELS), obs_stat.shape
      obs_stat = obs_stat / np.sum(obs_stat, axis=1, keepdims=True)

      # For fully visible. Mask out all but fully visible
      #full_mask = mask_zeros.copy()
      #full_mask[:, part_row_slice, part_col_slice, :] = 1
      #grid.mask = full_mask
      #full_stat = STAT(grid, axis=(1, 2))

      # For fully visible, use model trained on full images
      full_stat = full_net_preds

      # Clip full, as use in log
      full_stat = full_stat.clip(EPSILON, 1 - EPSILON)

      # Save cross entropy
      no_to_full[:, row, col] = (
        -1 * np.sum(obs_stat * np.log(full_stat), axis=1))

  assert no_to_full.shape == (pred_shape[0], cross_rows, cross_cols)
  return no_to_full
