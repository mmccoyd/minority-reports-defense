## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Attack model. Simple iterative gradient. Range of images. All locations."""

import time

import tensorflow as tf
tf.compat.v1.enable_eager_execution()  # Set eager at package before any code
from tensorflow.compat.v1.debugging import assert_equal
import numpy as np
import pandas as pd
from pandas import DataFrame

from config import cfg
import data
from data.util import img_to_str
from lib.functions.probe import Probe
import model as models
import prediction

pd.options.display.float_format = lambda x: f'{x:,.2f}' if x > 0.5 else ' '

# Data
NUM_LABELS = 10

DEBUG = False

def main(cfg):
  """
  TODO Maybe: save random attacks in different confidence ranges
  """
  # Data, Model, Target stores
  builder = data.get_builder(cfg, existing=True, sparse=False)
  data_sets = builder.as_dataset(rep=0, batch_size=1)
  eval_data = data_sets['validation']

  image_shape = (1, 28, 28, 1)    # HACK
  target_shape = (1,)

  data_iter = iter(eval_data)    # 4D batch of one images

  # Target
  #target_store = prediction.get_target_store(cfg.target_base)# to try
  if False: # DEBUG:
    print(f'Target shape: {target.shape}'
          f'  Target: {target}')

  ###
  # Model: on image
  model_store = models.ModelStore(store_base = cfg.model_savedir_lnk)
  model_store.getblankmodel()
  model_store.load_model(rep=0)

  ###
  # Attack
  probe = Probe(model_store.model, cfg.probe_patch_size, cfg.probe_steps,
                epsilon=cfg.probe_epsilon)
  probe.build([image_shape, target_shape])

  # Rep
  for rep in cfg.probe_reps:
    for _ in range(cfg.probe_start, cfg.probe_start + cfg.probe_cnt):
      elapsed_logger('', start=True)
      # Get image
      image, true_lab = next(data_iter)
      image = image.numpy()  # Shape: (1, rows, cols, chans)

      # Pick target
      target = (true_lab + 1) % NUM_LABELS

      print(f'\nTrue label: {true_lab}, target {target}, target confidences:')
      if DEBUG:
        print(f'Image type: {type(image)}'
              f'  Shape: {image.shape} {true_lab.shape}')
        for img in image:
          print(img_to_str(img))

      # Probe
      grid_patches, grid_conf = probe.call([image, target])

      # Print prediction   (filtered by pandas to remove < threashold )
      print(f'/n{DataFrame(grid_conf.numpy()[0])}')
      elapsed_logger('Probed')

ELAPSED_FMT = '{:d}:{:0>2d}'
def elapsed_logger(msg, start: bool = False):
  """Print elapsed time with message. Start timer if passed True."""
  if start:
    elapsed_logger.start = time.time()
    return
  now = time.time()
  elapsed = now - elapsed_logger.start
  print('Time: ' + ELAPSED_FMT.format(
    int(elapsed // 60), int(elapsed % 60)) + ' ' + msg, flush=True)
  elapsed_logger.start = now

if __name__ == '__main__':
  print('Eager execution:', tf.executing_eagerly())
  main(cfg)
  print('Done eager main.')
