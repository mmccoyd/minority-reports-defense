## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Put data config on disk, add symlink. The full prep for later stages."""

import contextlib
import os

from config import cfg
import data

def main(cfg):
  """Create data config on disk, add symlink.

  For debug, it also returns builder.
  """

  # Put data config on disk
  builder = data.builder(cfg.dataset, cfg.data_image_size,
                         cfg, existing=False)

  # Add symlink, if desired, after removing old
  if cfg.data_symlink_create:
    with contextlib.suppress(FileNotFoundError):
      os.remove(cfg.data_savedir_lnk)
    os.symlink(os.path.relpath(cfg.data_savedir, cfg.results_base),
               cfg.data_savedir_lnk)

  return builder # In case caller wants it.

if __name__ == '__main__':
  main(cfg)
