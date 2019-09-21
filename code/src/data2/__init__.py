## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Access to default DatasetBuilder. Some constants."""

from .config import DEFAULT_BATCH_SZ, SETS  # Our config, for use by below
from .buildersave import DatasetBuilderSave # if we just want images
from .buildersparse import DatasetBuilderSparse # if we also want sparse

def get_builder(cfg, *,
                train_ratio: float = 0.9,
                sparse = True,
                existing: bool = False):
  """Return our default, sparse, builder.

  Args:
  - sparse: whether to feed sparse arrays as well as images
  -
"""
  if sparse:
    class_ = DatasetBuilderSparse
  else:
    class_ = DatasetBuilderSave

  builder = class_(cfg, existing=existing, train_ratio=train_ratio)
  #print(builder)
  return builder
