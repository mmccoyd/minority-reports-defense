## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""The top level sequence: randomize, train, predict benign, pick, probe."""

from config import cfg

import data.main_randomize
import model.main_train
import model.main_train_report
import prediction.main_grid_predict
import prediction.main_lower_bound
import prediction.main_pick_targets
import plot.main_report_predicts
import attack.eager_attack2

OPTION = True # Optional parts to report intermediate results

def main(cfg):
  """Performs all currents steps. From dataprep, training, through attacking."""

  ###
  # DATA
  # Create randomizations of the train/validation indexes
  # To do n=foo replications of the train, predict, attack experiment.
  data.main_randomize.main(cfg) # Result -> Train

  ###
  # Train
  # Train models
  model.main_train.main(cfg) # Result -> Predictions, Lower bound, Attack
  if OPTION:
    # Report accuracy
    model.main_train_report.main(cfg)

  ###
  # Predict on benign images, validation/test
  # Creating occluded prediction grid
  prediction.main_grid_predict.main(cfg) # Result -> Lower bound, Pick targets
  if OPTION:
    # Report some prediction grids.
    plot.main_report_predicts.main(cfg)

  ###
  # Certified Accuracy
  # Which images are vulnerable to attack
  prediction.main_lower_bound.main(cfg)

  ###
  # Attack: adaptive robust accuracy
  # Pick targets
  prediction.main_pick_targets.main(cfg) # -> probes
  # Probe for adversarial
  attack.eager_attack2.main(cfg)

if __name__ == '__main__':
  main(cfg)
