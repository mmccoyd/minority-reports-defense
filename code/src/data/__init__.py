## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Access to default DatasetBuilder."""

from .config import DEFAULT_BATCH_SZ, SETS  # Our config, for use in package
from .buildersave import DatasetBuilderSave

def get_builder(cfg, *,
                existing: bool = False):
  """Return our default builder that saved randomization."""
  return DatasetBuilderSave(cfg, existing=existing)
