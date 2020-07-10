## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

import tensorflow.keras.backend as K
import tensorflow.keras.callbacks as callbacks

class CSVLoggerWLr(callbacks.CSVLogger):
  """Callback extends CSVLogger by adding optimizers learning rate."""

  def on_epoch_begin(self, epoch, logs=None):
    if not hasattr(self.model.optimizer, 'lr'):
      raise ValueError('Optimizer must have a "lr" attribute.')
    super().on_epoch_begin(epoch, logs)

  def on_epoch_end(self, epoch, logs=None):
    """Add learning rate to logs to CSV."""
    logs = logs or {}
    logs['lr'] = float(K.get_value(self.model.optimizer.lr))
    super().on_epoch_end(epoch, logs)
