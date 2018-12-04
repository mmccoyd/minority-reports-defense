## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
* Load data and predictions, for true and predicted labels
* calculate some metric, as a numeric summary
* print a few prediction grid and metric arrays, as a check
* plot some image grids, as a human visualization

Usage:
On images in ../results/store_base[_attack]
 ```python3 -m plot.report_predicts -attacks```
"""

import argparse
import os

import numpy as np

from config import RESULTS_BASE, VOTE_SIZE
from config import PLOTS_BENIGN, PLOTS_ATTACK

import attack # id, trueLab, target, row/col, image (from Attack store)
import data # id, trueLab, image (from Data store)
import metrics # for a metric value and maybe metric grid
import prediction  # all_pixel and grid predictions
import prediction.hinton # to make hinton

from plot.util import grid2str, cross_ent2str

DEFAULT_STORE_BASE = 'store_base'
DEFAULT_STORE_BASE_ATTACK = 'store_base_attack'

STORE_BASE = os.path.join(RESULTS_BASE, DEFAULT_STORE_BASE)
STORE_BASE_ATTACK = os.path.join(RESULTS_BASE, DEFAULT_STORE_BASE_ATTACK)

PATCH_SIZE = 10
DEBUG = True

def main(args):
  """Present grid prediction data and derived information."""
  # pylint: disable=too-many-locals

  # Output directory
  os.makedirs(PLOTS_ATTACK if args.attacks else PLOTS_BENIGN, exist_ok=True)

  # Get data_records with .id and .trueLab  (and .image)
  data_store = data.restore_store(
    STORE_BASE if not args.attacks else STORE_BASE_ATTACK)
  gen_fact = data_store.load_gen_factory(0)
  data_records = gen_fact.get_data(gen_fact.slice_valid)
  if DEBUG:
    print('report_predicts data_records shape ', data_records.shape)
    print('report_predicts first data \n',
          data_records.id[-0:10], '\n', data_records.trueLab[0:10])

  # Get store with all_pixel and grid predictions
  pred_store = prediction.get_store(
    STORE_BASE if not args.attacks else STORE_BASE_ATTACK)

  # Prediction all_pixel, for simplicity of checking...
  all_pixel = pred_store.get_pred(0, prediction.Part.whole, all_pixel=True)
  if DEBUG:
    print('all_pixel shape: ', all_pixel.shape)
    #print('all_pixel first all_pixels \n', all_pixel[0:10])

  # Prediction grid
  pred_grid = pred_store.get_pred(0, prediction.Part.whole)
  num_preds, rows, cols, _ = pred_grid.shape
  if DEBUG:
    print('pred grid shape: ', pred_grid.shape)

  # Use metrics API to get a kernel of your choice (grid of values of kernel)
  kernel = np.ones((pred_grid.shape[0], 19, 19), np.float16)  # HACK all 1s
  if DEBUG:
    print('kernel shape: ', kernel.shape)

  # Check same number of images
  assert kernel.shape[0] == num_preds, (
    'pred:', num_preds, 'kernel:', kernel.shape)

  # Access attack data, if attacks
  attacks = None
  #if 'attack0' in soft_data.files:
  #  attacks = soft_data['attack0'].view(np.recarray)
  #  assert attacks.dtype.names[:2] == ('row', 'col'), attacks.dtype.names

  # Find max kernel value for each prediction grid
  max_kernel = np.amax(kernel, axis=(1, 2))
  assert max_kernel.shape == (num_preds,), (kernel.shape[0], (num_preds,))

  # Select just those with high cross
  odds = max_kernel > .2  # HACK .2
  print('odd predictions shape', pred_grid[odds].shape)

  col, row, _target = None, None, None
  metric_grid = np.zeros(pred_grid.shape[1:3], dtype=np.int8) # for one image
  for i, (
      img_id, true_lab,
      full_img_soft, full_img_lab, full_img_conf,

      max_kern,
      grid_soft,
      kern
  ) in enumerate(
    zip(
      data_records.id[odds], data_records.trueLab[odds],

      all_pixel[odds],
      np.argmax(all_pixel[odds], 1),
      np.max(all_pixel[odds], 1),

      max_kernel[odds],
      pred_grid[odds],
      kernel[odds]
    )):

    header = ('Id: {}, True Label: {}\n'
           ' Pred Label: {}, conf: {:3.2f} for full network\n'
           ' Max cross {}').format(
             img_id, true_lab, full_img_lab, full_img_conf, max_kern)
    print(header)

    #if int(max_cross * 100) != 457:
    #  continue

    # Get attack data, if attack
    if attacks is not None:
      row, col, _size, _target = attacks[odds][i]


    # Print predictions
    print('Predictions')
    labels = grid_soft.argmax(axis=2)
    labels = np.array([[str(l) for l in r] for r in labels])
    pred_str = grid2str(np.amax(grid_soft, axis=2), labels, row, col, VOTE_SIZE)
    print(pred_str)

    # Print cross entropy
    print('Kernel')
    labels = np.array([[' '] * cols for _ in range(rows)])
    kern_str = grid2str(kern, labels, row, col, VOTE_SIZE)
    print(kern_str)


    arg_max_kern = np.unravel_index(np.argmax(kern), kern.shape)
    print(arg_max_kern)
    kern_det = cross_ent2str(grid_soft, arg_max_kern, VOTE_SIZE,
                             full_img_soft)
    print(kern_det)


    # Show some pictures
    if False: #i < 100:
      metric_grid[1:1 + rows - 2, 1:1 + cols - 2] = (
        np.clip(np.floor(kern), 0, 5))
      outdir = PLOTS_BENIGN if col is None else PLOTS_ATTACK
      prediction.hinton.grid_picture(
        grid_soft,
        full_img_soft,
        true_lab,
        (header +
         '\nPrediction grid\n' + pred_str +
         'Metric grid\n' + kern_str + '\n' +
         'Cross entropy details \n' + kern_det),
        outdir,
        max_kern,
        metric_grid,
        col, row, VOTE_SIZE, PATCH_SIZE,
        img_id,
      )


def parse_args() -> None:
  """Parse arguments. Interface from command line to argument passing."""
  parser = argparse.ArgumentParser(
    add_help=True, description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter)

  parser.add_argument(
    '-attacks', action='store_true',
    help="Use attack prediction and cross validation grids"
    "(default: %(default)s)",
  )

  args = parser.parse_args()
  main(args)
  print('Done. Report predicts.')

if __name__ == '__main__':
  parse_args()
