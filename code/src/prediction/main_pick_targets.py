## Copyright (C) 2018, 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Pick and store attack targets for each repetition of (validation) images.

Input:  ../results/data_store/model_store
  model_store    for reps
  preds[n].npz for images to predict

Output: ../results/data_store/model_store/targets
  targets_predict_range[n].gz             w/ target choice per validation image

Usage:
  ```
  src$ python3 -m prediction.main_pick_targets
  ```
"""
from contextlib import ExitStack, redirect_stdout
import os

import numpy as np  # to set seed

from config import cfg

import data
import model as models  # for default store base, and to read for number of reps
import prediction  # for softmax of base images to pick most/least likely target
import prediction.config as pred_cnf

DEBUG = 0

HACK_TRIM = 5000

TRAIN_RATIO = 0.9
DATA_SPARSE = True

# Which images
START_IMAGE = 0
NUM_IMAGES = 500


_LOG_NAME = 'targets_log.txt'

def main(cfg) -> None:
  """Pick and store attack targets."""
  # pylint: disable=too-many-locals,too-many-branches

  def one_experiment(rep):
    """Pick targets for one repetition."""
    print('\nRepeat', rep)
    # Get validation data for base images and original labels
    #gen_fact = dataset.get_gen_factory(rep)
    #base_images = gen_fact.get_data(gen_fact.slice_valid)
    #labels = base_images.trueLab[START_IMAGE:START_IMAGE + NUM_IMAGES]
    #ids = base_images.id[START_IMAGE:START_IMAGE + NUM_IMAGES]

    # Get validation data for base images and original labels
    base_images = builder.as_data(rep)
    labels = base_images['validation'][1]
    ids = np.zeros(labels.shape, dtype=np.int8)

    # Find and save predictions, miss labels, a random low prediction as target
    pred_soft, _ids = pred_store.get_pred( # Get full image softmax
      rep, prediction.Part.whole,
      occlude_trained=True)

    print('pred size', pred_soft.shape)
    pred_soft = pred_soft[:HACK_TRIM]
    print('pred size', pred_soft.shape, 'post hack trim.')

    pred_soft = pred_soft[START_IMAGE:START_IMAGE + NUM_IMAGES]

    targetstore.create_rep(ids[START_IMAGE:START_IMAGE + NUM_IMAGES],
                           labels[START_IMAGE:START_IMAGE + NUM_IMAGES],
                           pred_soft, rep)

  with ExitStack() as stack:
    # Create attack storage directory, start log, add readme
    os.makedirs(cfg.target_base)
    with open(os.path.join(cfg.target_base, 'README.md'), 'w') as readme:
      readme.write(pred_cnf._TARGET_README)

    # With our log file
    with open(os.path.join(cfg.target_base, _LOG_NAME), 'w') as f_out:
      with redirect_stdout(f_out):

        # Log attack parameters
        print('Attack: start image {} num images {}, '.format(
          START_IMAGE, NUM_IMAGES))

        # Inputs: data generator factory, model store, pred_store
        builder = data.get_builder(cfg, existing=True, train_ratio=TRAIN_RATIO,
                                    sparse=DATA_SPARSE) # for image labels
        modelstore = models.ModelStore(store_base = cfg.model_savedir_lnk)# reps
        pred_store = prediction.PredStore(cfg.model_savedir_lnk)# for occl pred

        # Output
        targetstore = prediction.PredTargetStore(cfg.target_base)

        # Pick targets for each experiment's data
        for rep in range(modelstore.repeats):
          one_experiment(rep)

        print('Done\n')

if __name__ == '__main__':
  main(cfg)
  print('Done. Pick targets.')
