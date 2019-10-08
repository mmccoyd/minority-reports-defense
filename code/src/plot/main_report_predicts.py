## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Create hinton diagram of several image predictions.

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

from config import cfg
import attack # id, trueLab, target, row/col, image (from Attack store)
import data # id, trueLab, image (from Data store)
import metrics # for a metric value and maybe metric grid
import prediction  # all_pixel and grid predictions
import prediction.hinton # to make hinton

from plot.util import grid2str, cross_ent2str

STORE_BASE = os.path.join(cfg.results_base, 'store_base')
STORE_BASE_ATTACK = os.path.join(cfg.results_base, 'store_base')

TRAIN_RATIO = 0.9
PATCH_SIZE = 6
REP = 0
HACK_TRIM = 2000

DEBUG = True

def main(cfg):
  """Present grid prediction data and derived information."""
  # pylint: disable=too-many-locals

  # Output directory
  os.makedirs(cfg.plots_attack if cfg.use_attacks else cfg.plots_benign,
              exist_ok=True)

  ### Predictions
  # Prediction store, with all_pixel and grid predictions
  pred_store = prediction.PredStore(
    None if cfg.use_attacks else cfg.model_savedir_lnk)# for occl pred
  if DEBUG:
    print('Pred store: ', os.path.realpath(pred_store._store_base))

  # Prediction all_pixel, for simplicity of checking...
  all_pixel_softmax, _names = pred_store.get_pred(REP, prediction.Part.whole,
                                                  occlude_trained=True)
  all_pixel_softmax = all_pixel_softmax[:HACK_TRIM]
  if DEBUG:
    print('all_pixel shape: ', all_pixel_softmax.shape)
    #print('all_pixel first all_pixels \n', all_pixel_softmax[0:10])

  # Prediction grid
  grid_softmax, _names= pred_store.get_pred(REP, prediction.Part.whole)
  grid_softmax = grid_softmax[:HACK_TRIM]
  num_preds, rows, cols, _ = grid_softmax.shape
  if DEBUG:
    print('pred grid shape: ', grid_softmax.shape)

  ### Data
  # Data store: .id, .trueLab, .image (orig)
  if not cfg.use_attacks:
    builder = data.get_builder(cfg, existing=True, train_ratio=TRAIN_RATIO,
                               sparse=False)
    data_records = builder.as_data(REP)['validation'][1]

  ### Attack
  # Attack store: .id, .trueLab, .target, .row/.col, .image
  else:
    attack_store = attack.get_store(STORE_BASE_ATTACK)
    gen_fact = attack_store.load_gen_attacks(REP)
    data_records = gen_fact.get_data(gen_fact.slice_whole)#->structured rec arra
    if DEBUG:
      print('data_rec', data_records.dtype)

  # Trim
  data_records = data_records[:grid_softmax.shape[0]] # trim to pred size
  data_records = data_records[:HACK_TRIM]  # Hack down and to label
  if DEBUG:
    print('\nreport_predicts data_records shape ', data_records.shape)
    print('report_predicts first few images:\n'
          #f'  id: {data_records.id[:10]}\n'
          f'  trueLab: {data_records[:10]}\n\n') #.trueLab[:10]


  ### Metric filtering
  #metric_store = metrics.get_store(
  #  STORE_BASE_ATTACK if cfg.use_attacks else STORE_BASE)
  #met_vals, met_names = metric_store.read_metrics(REP)
  #met_vals = met_vals[:HACK_TRIM]
  #if DEBUG:
  #  print('met_vals\n', met_vals[:10])


  # Use metrics API to get a kernel of your choice (grid of values of kernel)
  #kernel = np.ones((grid_softmax.shape[0], 19, 19), np.float16)  # HACK all 1s
  kernel = np.ones((grid_softmax.shape[0], 35, 35), np.float16)  # HACK all 1s
  if DEBUG:
    print('kernel shape: ', kernel.shape)
  # Check same number of images
  assert kernel.shape[0] == num_preds, (
    'pred:', num_preds, 'kernel:', kernel.shape)

  # Find max kernel value for each prediction grid
  #our_metric = met_vals[:, 3]
  #    #np.arange(grid_softmax.shape[0]) #np.amax(kernel, axis=(1, 2))
  #if DEBUG:
  #  print('out_metric\n', our_metric[:20])
  #assert our_metric.shape == (num_preds,), (kernel.shape[0], (num_preds,))

  # Select just those with high metric
  #odds = our_metric == 10  # HACK .2
  #print('odd predictions:\n'
  #      '  shape {}\n'.format(grid_softmax[odds].shape,))
  #print('odds\n', odds[:20],
  #      '\nnum odds:', np.count_nonzero(odds))

  #metric_grid = np.zeros(grid_softmax.shape[1:3], dtype=np.int8) #for one image
  for i, (
      data_record, # Really now just the trueLabel

      all_softmax,
      grid_softmax,

      #m_vals,
      kern
  ) in enumerate(
    zip(
      data_records,#[odds],

      all_pixel_softmax,#[odds],
      grid_softmax,#[odds],

      #met_vals,#[odds],
      kernel,#[odds]
    )):
    #if DEBUG:
    #  print(data_record.shape)

    # Header
    header = f'\nTrue Label: {data_record}\n'  #, Id: {0.id}\n'
    #header += '  Track: {0.track}\n'.format(data_record)
    if cfg.use_attacks:
      header += ('  Target {0.target}, row {0.row}, col {0.col}'
                 ', patch {0.patch}\n'.format(data_record))
    header += ('  Pred Label: {}, conf: {:3.2f} for all_pixel\n'.format(
               all_softmax.argmax(), all_softmax.max()))
    #          '  Metric {}').format(
    header += '\n'
    print(header)

    # Prediction grid
    print('Predictions grid')
    labels = grid_softmax.argmax(axis=2)
    labels = np.array([['{: >2}'.format(l) for l in r] for r in labels])
    if cfg.use_attacks:
      row, col = data_record.row, data_record.col
    else:
      row, col = None, None
    pred_str = grid2str(np.amax(grid_softmax, axis=2),
                        labels, row, col, cfg.vote_size)
    print(pred_str)

    # Metric
    kern_det = ''
    #arg_max_kern = np.unravel_index(np.argmax(kern), kern.shape)
    ##print(arg_max_kern)
    #kern_det = cross_ent2str(grid_soft, arg_max_kern, cfg.vote_size,
    #                         full_img_soft)
    ##print(kern_det)

    # Metric grid
    kern_str = ''
    #print('Kernel')
    #labels = np.array([[' '] * cols for _ in range(rows)])
    #kern_str = grid2str(kern, labels, row, col, cfg.vote_size)
    #print(kern_str)


    # Show some pictures
    if False: #i < 100:
      #metric_grid[1:1 + rows - 2, 1:1 + cols - 2] = (
      #  np.clip(np.floor(kern), 0, 5))
      outdir = cfg.plots_attack if cfg.use_attacks else cfg.plots_benign
      prediction.hinton.grid_picture(
        data_record,

        all_softmax,
        grid_softmax,

        (header +
         '\nPrediction grid\n' + pred_str +
         'Metric grid\n' + kern_str + '\n' +
         'Cross entropy details \n' + kern_det),
        outdir,
        data_record.image,

        #m_vals,

        vote_size=cfg.vote_size,
      )




if __name__ == '__main__':
  main(cfg)
  print('Done. Report predicts.')
