## Copyright (C) 2109 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

from time import time

from tensorflow.keras.callbacks import Callback, TensorBoard

class Accuracy(Callback):
  """Callback logs final train and validation accuracy, elapsed time."""

  def __init__(self, gen_fact):
    """Save generator factory."""
    self.gen = gen_fact
    self.start = None

  def on_train_begin(self, _logs=None):
    """Start timer."""
    self.start = time()
    assert self.model.metrics_names[1] == 'acc'
    assert self.model.metrics_names[2] == 'confidence'

  def on_train_end(self, _logs=None):
    gen = self.gen

    train_metrics = self.model.evaluate(
      gen.get_dataset(gen.slice_train).make_one_shot_iterator(),
      steps = gen.train_batches, verbose=0)

    val_metrics = self.model.evaluate(
      gen.get_dataset(gen.slice_valid).make_one_shot_iterator(),
      steps = gen.valid_batches, verbose=0)

    print(('ACB: Train acc: {t_a:7.5f} '
             'Validation acc: {v_a:7.5f}  con: {v_c:7.5f} '
           'Took {time:5.0f} seconds').format(
             t_a=train_metrics[1],
             v_a=val_metrics[1], v_c=val_metrics[2], time=time()-self.start),
          flush=True)
