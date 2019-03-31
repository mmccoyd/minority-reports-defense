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
  src$ python3 -m attack.main_pick_targets
  ```
"""
from contextlib import ExitStack, redirect_stdout
import os

import numpy as np  # to set seed

from config import cfg

import attack.config as att_cnf
import attack.store_target
import data
import model  # for default store base, and to read for number of reps
import prediction  # for softmax of base images to pick most/least likely target

DEBUG = 0

# Which images
START_IMAGE = 0
NUM_IMAGES = 500

_LOG_NAME = 'targets_log.txt'

def run(cfg) -> None:
  """Pick and store attack targets."""
  # pylint: disable=too-many-locals,too-many-branches

  def one_experiment(rep):
    """Pick targets for one repetition."""
    print('\nRepeat', rep)

    # Get validation data for base images and original labels
    gen_fact = dataset.get_gen_factory(rep)
    base_images = gen_fact.get_data(gen_fact.slice_valid)
    labels = base_images.trueLab[START_IMAGE:START_IMAGE + NUM_IMAGES]
    ids = base_images.id[START_IMAGE:START_IMAGE + NUM_IMAGES]

    # Find and save predictions, miss labels, a random low prediction as target
    pred_soft, _ids = pred_store.get_pred( # Get full image softmax
      rep, prediction.Part.whole,
      all_pixel=True)
    pred_soft = pred_soft[START_IMAGE:START_IMAGE + NUM_IMAGES]
    targetstore.create_rep(ids, labels, pred_soft, rep)

  with ExitStack() as stack:
    # Create attack storage directory, start log, add readme
    os.makedirs(cfg.target_base)
    with open(os.path.join(cfg.target_base, 'README.md'), 'w') as readme:
      readme.write(att_cnf._README)

    # With our log file
    with open(os.path.join(cfg.target_base, _LOG_NAME), 'w') as f_out:
      with redirect_stdout(f_out):

        # Log attack parameters
        print('Attack: start image {} num images {}, '.format(
          START_IMAGE, NUM_IMAGES))

        # Inputs: data generator factory, model store, pred_store
        dataset = data.restore_store(cfg.data_savedir_lnk)  # for image labels
        modelstore = model.getmodelstore(cfg.model_savedir_lnk) # reps
        pred_store = prediction.get_store(cfg.model_savedir_lnk) # for occl pred

        # Output
        targetstore = attack.store_target.PredTargetStore(cfg.target_base)

        # Pick targets for each experiment's data
        for rep in range(modelstore.repeats):
          one_experiment(rep)

        print('Done\n')

if __name__ == '__main__':
  run(cfg)
  print('Done. Pick targets.')
