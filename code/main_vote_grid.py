## main_vote_grid.py - Find vote area cross entropies from classification file
##
## Copyright (C) 2017, Won Park <wonpark@berkeley.edu>,
##                     Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Find vote area cross entropies from classification file

Usage:

On validation in ../results/models/models:
 python3 -m main_vote_grid

On attack images in ../results/attacks/
 python3 -m main_vote_grid -use-attack

"""

import argparse
import contextlib
import math
import os

import numpy as np

from config import DEFAULT_GRIDSBASE
from config import DEFAULT_GRIDS_VALIDATION, DEFAULT_GRIDS_ATTACK

OUTPUT_FILE = "_cross.npz"
EPSILON = 1e-10  # use: taking log

STICKER_SIZE = 6
DEFAULT_VOTE_SIZE = 3


def create_cross_entropy_grid_softmax(predictions, vote_size) -> np.ndarray:
  """Measure cross entropy between all voting areas and rest of image.

  Predictions should be shape (<num_images>, <rows>, <cols>, <labels>)
  """

  def partial_rows(vote_top):
    """Find partially obscure range for the sticker,
    assumes vote size of three"""
    top = max(vote_top - 1 - STICKER_SIZE, 0)
    bottom = min(vote_top + 1 + STICKER_SIZE, pred_rows)
    return slice(top, bottom), bottom - top

  def partial_cols(vote_left):
    left = max(vote_left - 1 - STICKER_SIZE, 0)
    right = min(vote_left + 1 + STICKER_SIZE, pred_cols)
    return slice(left, right), right - left

  # Get image shape. Calc number of obscured and visible predictions
  pred_shape = predictions.shape
  _, pred_rows, pred_cols, _ = pred_shape
  num_preds = pred_rows * pred_cols  # number of predictions per image
  num_obs = vote_size * vote_size  # number of predictions in obscure area

  cross_rows = pred_rows - vote_size + 1
  cross_cols = pred_cols - vote_size + 1

  # For each image, sum of softmaxes across all obscures (images, 1, 1, labels)
  all_soft_sum = predictions.sum(axis=(1, 2))

  cross_grid = np.zeros((pred_shape[0], cross_rows, cross_cols),
                        dtype=np.float16)

  # Find cross entropy for each voting grid position
  for row in range(cross_rows):
    part_row_slice, part_rows = partial_rows(row)
    # print('row', row, part_row_slice, part_rows)

    for col in range(cross_cols):
      part_col_slice, part_cols = partial_cols(col)
      # print('col', col, part_col_slice, part_cols)

      # number of partial and fully obscured
      num_part_and_full = part_rows * part_cols

      # Sums of softmax within fully and partially obscured areas
      obs_soft_sum = predictions[
          :, row:row+vote_size, col:col+vote_size, :].sum(axis=(1, 2))
      obs_and_partial_soft_sum = predictions[
          :, part_row_slice, part_col_slice, :].sum(axis=(1, 2))
      partial_soft_sum = obs_and_partial_soft_sum - obs_soft_sum
      visible_soft_sum = all_soft_sum - obs_and_partial_soft_sum

      # Mean softmax
      obs_soft = obs_soft_sum / num_obs
      partial_soft = partial_soft_sum / (num_part_and_full - num_obs)
      vis_soft = visible_soft_sum / (num_preds - num_part_and_full)

      # Clip vis_soft
      vis_soft = vis_soft.clip(EPSILON, 1 - EPSILON)

      # Save cross entropy
      cross_grid[:, row, col] = - np.sum(obs_soft * np.log(vis_soft), axis=1)

  return cross_grid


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
          cross_entropy_val -= outside_dist[value] * math.log(
              inside_dist[value])

      cross_entropy_row.append(cross_entropy_val)

    cross_entropy_image.append(cross_entropy_row)

  return cross_entropy_image


def parse_input_file(args):
  """
  Parse input file, save cross entropy to new file.
  """
  # Choose validation or attack predicts
  if args.use_attack:
    args.predicts = os.path.join(DEFAULT_GRIDSBASE, DEFAULT_GRIDS_ATTACK)
    link = os.path.join(
      DEFAULT_GRIDSBASE,
      os.path.splitext(DEFAULT_GRIDS_ATTACK)[0] + '_cross.npz')
  else:
    args.predicts = os.path.join(DEFAULT_GRIDSBASE, DEFAULT_GRIDS_VALIDATION)
    link = os.path.join(
      DEFAULT_GRIDSBASE,
      os.path.splitext(DEFAULT_GRIDS_VALIDATION)[0] + '_cross.npz')

  # Get real predicts file name
  args.predicts = os.path.realpath(args.predicts)

  # Read .npz file
  input_data = np.load(args.predicts)
  config = input_data['config'][0].view(np.recarray)

  # Find cross of prediction for each repeat
  res_dict = {}
  for rep in [0] if args.use_attack else range(config.repeats):

    predictions = input_data['grid{}'.format(rep)].astype(np.float32)
    if (args.uselabel):
      cross_entropy_grid = create_cross_entropy_grid(predictions,
                                                     args.votesize)
    else:
      cross_entropy_grid = create_cross_entropy_grid_softmax(predictions,
                                                             args.votesize)

    res_dict['cross{}'.format(rep)] = cross_entropy_grid

  # Save cross entropy. Symlink it.
  head, tail = os.path.split(args.predicts)
  base, _ = os.path.splitext(tail)
  npz_file = os.path.join(head, base + '_cross.npz')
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
    '-uselabel', action='store_true',
    help="Use most likely label instead of full softmax.",
  )

  args = parser.parse_args()
  parse_input_file(args)

if __name__ == '__main__':
  parse_args()
