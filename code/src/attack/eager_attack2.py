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

import attack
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
  image_shape = (1,) + builder.info.features['image'].shape
  target_shape = (1,)
  model_store = models.ModelStore(store_base = cfg.model_savedir_lnk)
  model_store.getblankmodel()
  target_store = prediction.PredTargetStore(cfg.target_base)

  # Rep
  for rep in cfg.probe_reps:
    # Data, Targets
    eval_data = (builder.as_dataset(rep=rep, batch_size=1)['validation']
                 .skip(cfg.probe_start)
                 .take(cfg.probe_cnt)) # gives batches of (1, rows, cols, chan)
    targets = target_store.get_rep(rep=rep).aLowPred

    # Model, Probe
    model_store.load_model(rep=rep)
    probe = Probe(model_store.model, cfg)
    probe.build([image_shape, target_shape])
    probestore = attack.ProbeStore(cfg.target_base) # attack attempts

    with probestore.create_rep_batch(cfg.probe_patch_size, 999, rep,
                                     cfg.probe_start):
      # Image
      for img_num, (image, true_lab) in enumerate(eval_data):
        elapsed_logger('', start=True)
        img_num += cfg.probe_start
        target = targets[img_num][np.newaxis]

        print(f'\nImage: {img_num}, True label: {true_lab}, '
              f'target {target}, target confidences:')
        if DEBUG:
          print(f'Image type: {type(image)}'
                f'  Shape: {image.shape} {true_lab.shape}')
          for img in image:
            print(img_to_str(img))

        # Probe # TODO run probe in loop cycling through restart patches if fail
        highest, step, grid_patches, grid_conf = (
          probe.call([image, target]))  # TODO add restart index in arg array

        # Print prediction   (filtered by pandas to remove < threashold )
        print(f'\n{DataFrame(grid_conf.numpy()[0])}')
        probestore.add((img_num, true_lab[0], target[0], highest > 0.5,
                        step, highest))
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
