## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.


from config import cfg

import data.main_randomize
import model.main_train
import model.main_train_report
import prediction.main_grid_predict
import prediction.main_pick_targets

def main(cfg):

  # Choose data randomization
  data.main_randomize.main(cfg)

  # Train models
  model.main_train.main(cfg)
  model.main_train_report.main(cfg)

  # Predictions
  prediction.main_grid_predict.main(cfg)

  # Pick targets
  prediction.main_pick_targets.main(cfg)

  # Probe for adversarial


if __name__ == '__main__':
  main(cfg)
