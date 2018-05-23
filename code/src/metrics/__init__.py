## Copyright (C) 2017-2018, Steven Chen <scchen@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
API for generating metrics from the outputs of the grid, to create
features for the Forest module.

Contents:

metrics.py: API entry point for forest and other users

all_metrics.py: imports current  metrics and places in dict.

base.py: baseclass for m_foo files providing metrics
m_foo.py: Metric classes, each provides one or more metrics

main_metrics.py: exercises metrics as a semi test



"""

__all__ = ["base", "example", "all_metrics"]

import metrics.metrics as m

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
