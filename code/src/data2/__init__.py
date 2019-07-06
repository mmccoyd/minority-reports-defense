## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Access to default DatasetBuilder. Some constants."""

from .config import DEFAULT_BATCH_SZ, SETS
from .mybuildersparse import DatasetBuilderSparse

def get_builder(cfg, existing: bool = False, train_ratio: float = 0.9):
  """Return our default, sparse, builder."""
  return DatasetBuilderSparse(
    cfg, existing=existing, train_ratio=train_ratio)
