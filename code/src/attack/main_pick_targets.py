## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Pick and store attack targets for each repetition of (validation) images.

Input:  ../results/storebase
  model[n]/    for all_pixel and occluded models
  preds[n].npz for images to predict

Output: ../results/attack_q_<date_time>
  targets_predict_range[n].gz             w/ target choice per validation image

Usage:
  ```
  src$ python3 -m attack.main_pick_targets
  ```
"""

import argparse
from contextlib import ExitStack, redirect_stdout
import datetime
import os

import numpy as np  # to set seed

from config import TIME_FORMAT, RESULTS_BASE
import data
import attack.store_target
import model # for default store base, and to read for number of reps
import prediction # for softmax of base images to pick most/least likely target
from util.tensor import _d_print

DEBUG = 0

# Command line argument defaults
START_IMAGE = 0
NUM_IMAGES = 500

DEFAULT_STORE_BASE = os.path.join(RESULTS_BASE, "attack_q_{0.now}")
ELAPSED_FMT = '{:d}:{:0>2d}'

_LOG_NAME = 'targets_log.txt'

def main(args) -> None:
  """Pick and store attack targets."""
  # pylint: disable=too-many-locals,too-many-branches

  def one_experiment(rep):
    """Pick targets for one repetition."""
    print('\nRepeat', rep)

    # Get validation data for base images and original labels
    gen_fact = dataset.load_gen_factory(rep)
    base_images = gen_fact.get_data(gen_fact.slice_valid)
    labels = base_images.trueLab[START_IMAGE:START_IMAGE + NUM_IMAGES]
    ids = base_images.id[START_IMAGE:START_IMAGE + NUM_IMAGES]

    # Find and save predictions, miss labels, a random low prediction as target
    pred_soft = pred_store.get_pred( # Get full image softmax
      rep, prediction.Part.whole,
      all_pixel=True)[START_IMAGE:START_IMAGE + NUM_IMAGES]
    targetstore.create_rep(ids, labels, pred_soft, rep)

  with ExitStack() as stack:
    # Get timestamp, and print
    args.now = datetime.datetime.now().strftime(TIME_FORMAT)
    print(args.now)

    # Create attack storage directory, start log, add readme
    attack_base = args.attack_base.format(args)
    os.makedirs(attack_base)
    with open(os.path.join(attack_base, 'README.md'), 'w') as readme:
      readme.write(_README)

    with open(os.path.join(attack_base, _LOG_NAME), 'w') as f_out:
      with redirect_stdout(f_out):

        # Log attack parameters
        print('Attack: start image {} num images {}, '.format(
          START_IMAGE, NUM_IMAGES))

        # Get dataset generator factory, model store
        dataset = data.restore_store(args.model_base)  # for image labels
        modelstore = model.getmodelstore(args.model_base, dataset.name)# # reps

        pred_store = prediction.get_store(args.model_base) # for full image pred
        targetstore = attack.store_target.PredTargetStore(attack_base) # results

        # Pick targets for each experiment's data
        for rep in range(modelstore.repeats):
          one_experiment(rep)

        print('Done\n')

def parse_args() -> None:
  """Parse arguments. Interface from command line to argument passing."""
  parser = argparse.ArgumentParser(
    add_help=True, description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter)

  parser.add_argument(
    '-model_base',
    default=os.path.join(RESULTS_BASE, model.DEFAULT_STORE_BASE),
    help="Base directory with models. "
         "To get images and make predictions. "
         "(default: %(default)s)",
  )
  parser.add_argument(
    '-attack_base', default=DEFAULT_STORE_BASE,
    help="Directory format string for experiment (attacks and predictions). "
         "To store selected targets. "
         "(default: %(default)s)",
  )

  args = parser.parse_args()
  main(args)
  print('Done, attack.')


_README = """\
# Least likely labels and attack result/images on them for all pixel model

Directory contains, for the all pixel model:

- Predictions for range of validation images
  with a least likely label chosen for each,
  done for each repetiton of model and dataset.
  Stored as:
  * Log file spanning all repetitions, targets_log.txt.
  * Text file of predictions for each repetition, gzip'd.

- Attack results, for the least likely targets, for different
  occlude, confidence, date with:
  - Log file
  - Rep directories (done) with:
    * Log, graphing successful positions
    * Metadata on successfull attack images
    * Attack images
    * Sub dir orig/ of base images of successful attacks.
"""

if __name__ == '__main__':
  parse_args()
