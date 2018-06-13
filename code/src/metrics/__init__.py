## Copyright (C) 2017-2018, Steven Chen <scchen@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
API for generating metrics from the outputs of the grid, to create
features for the Forest module.
"""

__all__ = ["base", "example", "all_metrics"]

import metrics.metrics_factory as m
import metrics.metrics_store as m_store

def create_factory():
  """
  Creates a metrics factory to generate metrics.

  Example usage:
    factory = metrics.create_factory()
    factory.add(data_name, full_net_preds, grid_preds, perm, true, is_attack)
    metrics_data = factory.get_datasets()

  :return: a MetricsFactory instance.
  """
  return m.MetricsFactory()

def get_store(store_base: str):
  """Return store to store and retrieve calculated metrics."""
  return m_store.MetricStore(store_base)
