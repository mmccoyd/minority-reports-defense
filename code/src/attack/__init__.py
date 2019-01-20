## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Access to target, probe, attack stores.
"""

import attack.store_target
import attack.store_probe
import attack.store_attack

DEFAULT_STORE_BASE_ATTACK = 'store_base_attack'
"""Default store name where attacks are stored. Should be under RESULTS_BASE."""

def get_target_store(store_base: str):
  """Factory for target store."""
  return attack.store_target.PredTargetStore(store_base)

def get_probe_store(store_base: str):
  """Factory for probe store."""
  return attack.store_probe.ProbeStore(store_base)

def get_store(store_base: str):
  """Factory for attack store."""
  return attack.store_attack.AttackStore(store_base)
