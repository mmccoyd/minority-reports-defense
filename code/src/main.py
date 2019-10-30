## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Randomize data, train, predict benign, pick targets, probe."""

from config import cfg

import data.main_randomize
import model.main_train
import model.main_train_report
import prediction.main_grid_predict
import prediction.main_pick_targets
import plot.main_report_predicts
import attack.eager_attack2

def main(cfg):
  """Performs all currents steps. From dataprep, training, through attacking."""

  # Randomize the data order, for each repetition
  data.main_randomize.main(cfg) # -> train

  # Train models
  model.main_train.main(cfg) # -> predictions
  model.main_train_report.main(cfg) # Optional

  # Predictions
  prediction.main_grid_predict.main(cfg) # -> targets
  plot.main_report_predicts.main(cfg) # Optional

  # Pick targets
  prediction.main_pick_targets.main(cfg) # -> probes

  # Probe for adversarial
  attack.eager_attack2.main(cfg)


if __name__ == '__main__':
  main(cfg)
