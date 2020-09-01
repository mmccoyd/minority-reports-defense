## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""The top level sequence: randomize, train, predict benign, pick, probe."""

import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'  # 0-INFO, 1-WARN, 2-ERROR, 3-FATAL

from config import cfg

import app.data_randomize
import app.train
import app.train_report
import predict.main_predict_grid
import predict.main_predict_plot
import predict.main_predict_stats
import metric.m_unan_vote.main_lower_bound
import metric.m_unan_vote_soft.main_lower_bound_soft
import metric.m_unan_vote_soft.main_lower_bound_soft2
import predict.main_pick_targets

#import attack.eager_attack2

REPORT = True # Optional parts to report intermediate results
PLOT = False

def main(cfg):
  """Perform all currents steps. From dataprep, training, through attacking."""

  ###
  # DATA
  # Create randomizations of the train/validation indexes, if non exists
  # To do n=foo replications of the train, predict, attack experiment.
  if not os.path.exists(cfg.data_savedir_lnk):
    app.data_randomize.main(cfg) # Result -> Train

  ###
  # Train
  # Train client model
  app.train.main(cfg) # Result -> Predictions, Lower bound, Attack
  if REPORT:
    # Report accuracy
    app.train_report.main(cfg)

  ###
  # Predict on benign images, validation/test
  # Creating occluded prediction grid
  predict.main_predict_grid.main(cfg)
  predict.main_predict_stats.main(cfg)
  if PLOT:
    # Plot some prediction grids
    predict.main_predict_plot.main(cfg)

  ###
  # Certified Accuracy
  # Which images are vulnerable to attack
  # Soft vote
  metric.m_unan_vote_soft.main_lower_bound_soft2.main(cfg)
  if PLOT:
    metric.m_unan_vote_soft.main_lower_plot.main(cfg)

  return


  if False:
    # Unanimous vote
    metric.m_unan_vote.main_lower_bound.main(cfg)
    metric.m_unan_vote.main_lower_plot.main(cfg)

  return

  ###
  # Attack: adaptive robust accuracy
  # Pick targets
  predict.main_pick_targets.main(cfg) # -> probes
  # Probe for adversarial
  attack.eager_attack2.main(cfg)

if __name__ == '__main__':
  main(cfg)
