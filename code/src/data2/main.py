## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Do module's full prep for next phases: data reps on disk, symlink."""

from contextlib import suppress
import os

from config import cfg
import data2

def main(cfg):
  """Create data randomizations on disk for each rep in cfg, add symlink.

  Intent is to save the randomization to disk for later use.
  For debug, it also returns builder.
  """

  builder = data2.get_builder(cfg, existing=False)

  # Create symlink, if desired, after removing old
  if cfg.data_symlink_create:
    with suppress(FileNotFoundError):
      os.remove(cfg.data_savedir_lnk)
    os.symlink(os.path.relpath(cfg.data_savedir, cfg.results_base),
               cfg.data_savedir_lnk)

  return builder

if __name__ == '__main__':
  main(cfg)
