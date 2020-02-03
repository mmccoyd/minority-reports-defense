## Copyright (C) 2017, Steven Chen <scchen@berkeley.edu>,
##                     Michael McCoyd <mmccoyd@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
The example metric, a lame example metric.

Module comment just names metric.
"""

import numpy as np

from .base import MetricBase

class ExampleMetric(MetricBase):
  """
  Returns constant metrics 0.0 and 1.0 for each image.

  Class comment gives metric details.
  Here is the details of exactly what it returns. It returns zeros and ones.

  Inherited methods need no comment, as just implementing API.
  """

  def get_metric_names(self):
    return ["example_zero", "example_one"]

  def get_metrics(self):
    metrics = np.empty((self.num_images, 2), dtype=np.float16)
    metrics[:, 0] = 0.0  # assigning for clarity, each metric in its own column
    metrics[:, 1] = 1.0
    return metrics
