## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Stores attack meta data and images.
Predictions go in the same directory but use the prediction package API.

We use these terms:
- Base image: Normal benign image used as start point for an attack.
- Probe: Trying a base image for attack, that might not succeed even undefended.
- Attack: Created image that fools the classifier, possibly just if undefended.


# Internal Details

We store probe and attack data in several subdirectories for one repetiton
  as they might be created in separate runs, as they take many hours.
We've called each such run a batch.

Code to access probe and attack metadata and attack images
  walks this subdirectory tree.

We return meta data in pandas DataFrames, usually indexed by base image id.
"""

import attack.store_target
import attack.store_attack

DEFAULT_STORE_BASE_ATTACK = 'store_base_attack'
"""Default store name where attacks are stored. Should be under RESULTS_BASE."""

def get_target_store(store_base: str):
  """Factory for target store."""
  return attack.store_target.PredTargetStore(store_base)

def get_store(store_base: str):
  """Factory for attack store."""
  return attack.store_attack.AttackStore(store_base)
