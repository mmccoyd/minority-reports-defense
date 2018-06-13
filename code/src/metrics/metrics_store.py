## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Store metric results from predictions. Allow retrieve through API.
"""

import gzip
import os.path
import numpy as np

class MetricStore(object):
  """Store and retrieval access to metrics, on disk."""

  def __init__(self, store_base: str):
    """Remember store_base."""
    self._store_base = store_base

  def save_metrics(self, met_names, metrics: np.ndarray, rep: int):
    """Save named metrics to store"""
    # Make data line format
    fmt = ' '.join([_SAVE_FMT.format(i) for i in range(len(met_names))]) + '\n'

    # Save data
    with gzip.open(self._get_rep_path(rep), mode='wt') as out:
      out.write(_HEADER)
      out.write('# ' + ' '.join(met_names) + '\n')
      for row in metrics:  # numpy savetxt was not working, so do by row
        out.write(fmt.format(row))

  def read_metrics(self, rep: int):
    """Read metrics from store."""
    # Get metric names
    with gzip.open(self._get_rep_path(rep), mode='rt') as in_f:
      for _ in range(_HEADER_LINES):
        next(in_f)
      met_names = in_f.readline()[1:].strip().split()

    # Get metric data
    #met_dtype = [(name, 'f2') for name in met_names]
    array = np.loadtxt(self._get_rep_path(rep), ndmin=2)
    print(array.shape)

    return array, met_names

  def _get_rep_path(self, rep: int) -> str:
    """Create rep path to store data."""
    return os.path.join(self._store_base, _STORE_FILE.format(rep=rep))

####
# Internal Details
_STORE_FILE = 'metrics{rep}.gz'
"""File to store repetition in."""

_HEADER = """\
# Metrics of image predictions
# Header lists metric names
# Lines list metrics
"""

_HEADER_LINES = 3
"""Lines of header before metric names is added."""

_SAVE_FMT = '{{0[{}]:5.2e}}'
"""Format string to create above output. Used once per metric/column."""
