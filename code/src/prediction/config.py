## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Config settings, mostly internal, for prediciton."""

_TARGET_README = """\
# If prediction is correct and a least likely label, for occlude trained model

Directory contains, for the occlude trained model:

- Predictions for range of validation images
  with a least likely label chosen for each,
  done for each repetiton of model and dataset.
  Stored as:
  * Log file spanning all repetitions, targets_log.txt.
  * Text file of predictions for each repetition, gzip'd.
"""
"""README file contents for target dir."""
