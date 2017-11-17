## main_vote_grid.py - Find vote area cross entropies from classification file
##
## Copyright (C) 2017, Won Park <wonpark@berkeley.edu>,
##                     Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Find vote area cross entropies from classification file

Usage:
  Validation images, in ../results/models/models:
  $ python3 -m main_vote_grid

  Attack images, in ../results/attacks/
  $ python3 -m main_vote_grid -use-attack

"""

import argparse
import contextlib
from  math import ceil, floor, log
import os
from typing import Tuple

import numpy as np
import numpy.ma as ma

from config import DEFAULT_GRIDSBASE
from config import DEFAULT_GRIDS_VALIDATION, DEFAULT_GRIDS_ATTACK

EPSILON = 1e-10  # use: taking log

STICKER_SIZE = 6
DEFAULT_VOTE_SIZE = 3
NUM_LABELS = 10

STAT = ma.median
STAT_NAME = '_median'

def create_sd_grid(grid, vote_size) -> np.ndarray:
  """Measure increase in standard deviation outside vote area.

  Predictions grid should be shape (<num_images>, <rows>, <cols>, <labels>)

  Find SD of each component of softmax within and outside vote area.
    outside allows range of full and partial
  Convert out side SD to units of inside SD.
  Sum component SDs.
    Options are taking SD of most likely label, but what if differ?

  """
  # pylint: disable=too-many-locals
  # Get image shape. Calc number of no sticker pixel and all predictions
  pred_shape = grid.shape
  _, pred_rows, pred_cols, pred_labels = pred_shape
  num_vote = vote_size * vote_size  # number of predictions with no sticker pix
  num_all = pred_rows * pred_cols  # number of predictions per image
  num_nonvote = num_all - num_vote

  num_cross_rows = pred_rows - vote_size + 1
  num_cross_cols = pred_cols - vote_size + 1

  # For each image, sum of softmaxes across all obscure networks
  soft_sum_all = grid.sum(axis=(1, 2), keepdims=True)  # -> (images, labels)

  # Arrays to hold cross entropies
  no_to_full = np.zeros((pred_shape[0], num_cross_rows, num_cross_cols),
                        dtype=np.float16)

  # Find cross entropy for each voting grid position
  for row in range(num_cross_rows):
    row_slice = slice(row, row + vote_size)

    for col in range(num_cross_cols):
      col_slice = slice(col, col + vote_size)

      # Voting part of grid
      grid_vote = grid[:, row_slice, col_slice, :]

      # Sum of vote and non-vote  (for getting means)
      soft_sum_vote = grid_vote.sum(axis=(1, 2), keepdims=True)
      assert soft_sum_vote.shape[1:] == (1, 1, pred_labels,)
      soft_sum_nonvote = soft_sum_all - soft_sum_vote
      assert soft_sum_nonvote.shape[1:] == (1, 1, pred_labels,)

      # Mean of each
      soft_mean_vote = soft_sum_vote / num_vote
      assert soft_mean_vote.shape[1:] == (1, 1, pred_labels,)
      soft_mean_nonvote = soft_sum_nonvote / num_nonvote

      # Deviations squared
      dev_from_vote = np.square(grid_vote - soft_mean_vote)  # vote grid
      assert dev_from_vote.shape[1:] == (vote_size, vote_size, pred_labels)
      dev_from_nonvote = np.square(grid - soft_mean_nonvote) # all grid
      assert dev_from_nonvote.shape[1:] == (pred_rows, pred_cols, pred_labels)

      # sums
      sum_devs_vote = dev_from_vote.sum(axis=(1, 2), keepdims=True)
      assert sum_devs_vote.shape[1:] == (1, 1, pred_labels,),\
             sum_devs_vote.shape

      sum_devs_all = dev_from_nonvote.sum(axis=(1, 2), keepdims=True) # all
      assert sum_devs_all.shape[1:] == (1, 1, pred_labels,),\
             sum_devs_all.shape

      sum_devs_all_vote = (dev_from_nonvote[:, row_slice, col_slice, :]
                           .sum(axis=(1, 2), keepdims=True)) # vote
      assert sum_devs_all_vote.shape[1:] == (1, 1, pred_labels,),\
             sum_devs_all_vote.shape

      sum_devs_nonvote = np.subtract(sum_devs_all, sum_devs_all_vote)
      assert sum_devs_nonvote.shape[1:] == (1, 1, pred_labels,),\
             sum_devs_nonvote.shape

      # means of sums-of-squares
      mean_devs_vote = np.divide(sum_devs_vote, num_vote)
      assert mean_devs_vote.shape[1:] == (1, 1, pred_labels,),\
              mean_devs_vote.shape
      mean_devs_nonvote = np.divide(sum_devs_nonvote, num_nonvote)
      assert mean_devs_nonvote.shape[1:] == (1, 1, pred_labels,),\
              mean_devs_nonvote.shape

      # Standard deviations
      sd_vote = np.sqrt(mean_devs_vote)
      assert sd_vote.shape[1:] == (1, 1, pred_labels,)
      sd_vote = np.clip(sd_vote, EPSILON, None)
      _sd_nonvote = np.sqrt(mean_devs_nonvote)

      # Soft max difference | vote - nonvote | / SD
      soft_diff = np.absolute(soft_mean_vote - soft_mean_nonvote)
      assert soft_diff.shape[1:] == (1, 1, pred_labels,),\
              soft_diff.shape
      soft_diff_scaled = np.divide(soft_diff, sd_vote)
      assert soft_diff_scaled.shape[1:] == (1, 1, pred_labels,),\
              soft_diff_scaled.shape

      # Take magnitude of scaled softmax differences
      soft_diff_mag = np.linalg.norm(soft_diff_scaled, axis=3)
      assert soft_diff_mag.shape[1:] == (1, 1),\
              soft_diff_mag.shape

      # Save softmax diff scaled by SD
      no_to_full[:, row, col] = np.squeeze(soft_diff_mag)

  return no_to_full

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


def create_cross_entropy_grid(predictions, size):
  """
  Creates the cross-entropy grid

  Inputs: size: size of voting window
          predictions: 3D numpy array.
  Returns: a 3D cross entropy grid that preserves order of data

  """
  #Create array to hold all cross-entropy values across all images
  cross_entropy_grid = []

  #Loop through all the images in validation set
  for image in predictions:
    cross_entropy_image = cross_entropy_per_image(image, size)
    cross_entropy_grid.append(cross_entropy_image)

  print(np.shape(cross_entropy_grid))
  return cross_entropy_grid


def cross_entropy_per_image(image, size):
  """
  Returns a cross-entropy grid of the image
  Inputs: size: size of voting window
          image: a 3D numpy array of softmax classifications for an image
  Returns: a cross entropy grid for the given image classification
  """
  # pylint: disable=too-many-locals

  #Convert form softmax to single value
  image = np.argmax(image, 2)

  cross_entropy_image = []

  #Loop through all the pixels
  for row in range(len(image) - size + 1):

    cross_entropy_row = []
    for col in range(len(image[0]) - size + 1):

      mask_rows = []
      mask_columns = []

      for j in range(size):
        for i in range(size):
          mask_rows.append(col + i)
          mask_columns.append(row + j)


      mask_array_outside = np.zeros((len(image), len(image[0])), dtype=bool)
      mask_array_outside[mask_rows, mask_columns] = True

      mask_array_inside = np.logical_not(mask_array_outside)


      outside_window = np.ma.masked_array(image, mask_array_outside)
      inside_window = np.ma.masked_array(image, mask_array_inside)

      #Flatted array and get rid of Mask
      flat_outside = np.ma.MaskedArray.compressed(outside_window)
      flat_inside = np.ma.MaskedArray.compressed(inside_window)


      #Obtain a probability distribution
      values, counts = np.unique(flat_outside, return_counts=True)
      prob = [count / len(flat_outside) for count in counts]
      outside_dist = dict(zip(values, prob))

      values, counts = np.unique(flat_inside, return_counts=True)
      prob = [count / len(flat_inside) for count in counts]
      inside_dist = dict(zip(values, prob))

      cross_entropy_val = 0

      for value in outside_dist.keys():
        if value in inside_dist:
          cross_entropy_val -= outside_dist[value] * log(
            inside_dist[value])

      cross_entropy_row.append(cross_entropy_val)

    cross_entropy_image.append(cross_entropy_row)

  return cross_entropy_image


def parse_input_file(args):
  """
  Parse input file, save cross entropy to new file.
  """
  # pylint: disable=too-many-locals
  # Set file for validation or attack predicts
  file = DEFAULT_GRIDS_ATTACK if args.use_attack else DEFAULT_GRIDS_VALIDATION
  args.predicts = os.path.join(DEFAULT_GRIDSBASE, file)
  link = os.path.join(DEFAULT_GRIDSBASE,
                      os.path.splitext(file)[0] + '_cross.npz')

  # Get real predicts file name
  args.predicts = os.path.realpath(args.predicts)

  # Read .npz file
  input_data = np.load(args.predicts)
  config = input_data['config'][0].view(np.recarray)

  # Find cross of prediction for each repeat
  res_dict = {}
  for rep in [0] if args.use_attack else range(config.repeats):

    predictions_grid = input_data['grid{}'.format(rep)].astype(np.float32)
    full_net_preds = input_data['full_net{}'.format(rep)].astype(np.float32)
    if args.usesd:
      cross_full = create_sd_grid(predictions_grid, args.votesize)

    elif args.uselabel:
      cross_full = create_cross_entropy_grid(predictions_grid, args.votesize)

    else:
      cross_full = cross_entropy_grid_softmax(
        predictions_grid, args.votesize, full_net_preds)

    #res_dict['cross_partfull{}'.format(rep)] = cross_partfull
    res_dict['cross_full{}'.format(rep)] = cross_full

  # Save cross entropy. Symlink it.
  head, tail = os.path.split(args.predicts)
  base, _ = os.path.splitext(tail)
  npz_file = os.path.join(head, base + STAT_NAME + '_cross.npz')
  np.savez_compressed(npz_file, **res_dict)
  with contextlib.suppress(FileNotFoundError):
    os.remove(link)
  os.symlink(npz_file, link)


def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(add_help=True, description=__doc__)

  parser.add_argument(
    '-votesize', type=int, default=DEFAULT_VOTE_SIZE,
    help="Size of vote are that sees none of attack sticker.",
  )
  parser.add_argument(
    '-use-attack', action='store_true',
    help="Use attack prediction file, not validation prediction file.",
  )
  parser.add_argument(
    '-usesd', action='store_true',
    help="Use standard deviation.",
  )
  parser.add_argument(
    '-uselabel', action='store_true',
    help="Use most likely label instead of full softmax.",
  )

  args = parser.parse_args()
  parse_input_file(args)

if __name__ == '__main__':
  parse_args()
