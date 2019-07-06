## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Test top level use of package."""

from contextlib import suppress
import os

from config import cfg  # sets a date-time field for the data store
import data2 as data

def main():

  # Get config
  cfg.dataset = 'mnist'
  cfg.reps = 10
  cfg.update()
  print(cfg)

  # Create DatasetBuilder
  print('\nCreate DatasetBuilder ......')
  cfg.data_symlink_create = True
  train_ratio=0.2
  builder = data.get_builder(cfg, train_ratio=train_ratio)
  print(builder)

  # Reload DatasetBuilder
  print('\nReload DatasetBuilder ......')
  train_ratio=0.4
  builder = data.get_builder(cfg, existing=True, train_ratio=train_ratio)
  print(builder)

if __name__ == '__main__':
  main()
