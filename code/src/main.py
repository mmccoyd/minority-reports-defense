## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.


from config import cfg

import data2.main_randomize
import model.main_train
import model.main_train_report

def main(cfg):

  # Choose data randomization
  data2.main_randomize.main(cfg)

  # Train models
  model.main_train.main(cfg)
  model.main_train_report.main(cfg)

  # TODO predictions

  # TODO pick targets

  # Probe for adversarial


if __name__ == '__main__':
  main(cfg)
