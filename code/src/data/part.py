## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Constants to define sections of a dataset: train|valid|test."""

class Part(object):
  """Detail partitions of the train and test data. Numbers may change."""
  train = 1
  valid = 2 # all the validation
  val1 = 3  # first half of validation
  val2 = 4  # second half of validation
  test = 30
