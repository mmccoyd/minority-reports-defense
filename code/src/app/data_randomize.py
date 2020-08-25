## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Put data repetitions on disk, add symlink. The full prep for later stages."""

from contextlib import suppress
import os

from config import cfg
import data

def main(cfg):
  """Create data randomizations on disk for each rep in cfg, add symlink.

  Intent is to save the randomization to disk for later use.
  For debug, it also returns builder.
  """

  # Put data repetitions on disk
  builder = data.get_builder(cfg.dataset, cfg.data_image_size,
                             cfg, existing=False)

  # Add symlink, if desired, after removing old
  if cfg.data_symlink_create:
    with suppress(FileNotFoundError):
      os.remove(cfg.data_savedir_lnk)
    os.symlink(os.path.relpath(cfg.data_savedir, cfg.results_base),
               cfg.data_savedir_lnk)

  return builder # In case caller wants it.

if __name__ == '__main__':
  main(cfg)
