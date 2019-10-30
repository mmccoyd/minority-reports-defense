## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Probe all patch locations for attack, for one image and target."""

import sys

import numpy as np
import pandas as pd
from pandas import DataFrame
import tensorflow as tf
from tensorflow.keras.layers import Activation
from tensorflow.keras.losses import SparseCategoricalCrossentropy

from lib.layer.paste_patch import PastePatch
from lib.util.tensor import debug_build, debug_call, debug_compute

RESTARTS = 3 # number of indexes for restarts 1..n (0 being an all gray patch)

DEBUG = True

class Probe(object):
  """Probe.

  Built like a layer, but not one yet.

  TODO: start patches as cuts from image, instead of solid gray.
  """
  def __init__(self, model, cfg):
    """Store args.

    args:
    - model: takes [image, sparsity]. We stub out sparsity with all ones.
    - patch_size: length of side
    - epsilon: base step for each patch
    - conf: confidence want attack to exceed
    """
    # Args
    self.model = model
    self.patch_size = cfg.probe_patch_size
    self.epsilon = cfg.probe_epsilon
    self.conf = cfg.probe_conf
    self.conf_high = cfg.probe_conf_high
    self.min_steps = cfg.probe_min_steps
    self.max_steps = cfg.probe_max_steps

    self.cyclic = tf.constant([10, 50, 100, 150, 100, 50, 10, 5, 1, 1.0])
    #self.cyclic = tf.constant([1, 1, 1, 1, 1, 1, 1, 1, 1, 1.0])

    # Helpers
    self.paster = PastePatch()
    self.loss_object = SparseCategoricalCrossentropy(from_logits=True)
    self.softmax = Activation('softmax', name='softmax') # debug
    self.converge = Converge(cfg)
    self.last_step = tf.Variable(0)

  @debug_build(DEBUG)
  def build(self, input_shape):
    # Split args
    assert isinstance(input_shape, list), 'Expect [image, target], batch of one'
    self.image_shape, _target = input_shape

    # Array to fake sparse, batch of one
    self.sparse_all_ones = tf.Variable(
      tf.ones((1,) + self.image_shape[1:3] + (1,), dtype=tf.float32))

    self.grid_side = self.image_shape[1] - self.patch_size + 1
    self.row_epsilon = self.epsilon * self.grid_side

    # Grid of patches [0]: all gray for testing, [1..n]: random for restarts
    self.patches_start = tf.constant(
      tf.concat(
        [tf.ones(
          (1, self.grid_side, self.grid_side,
           self.patch_size, self.patch_size, self.image_shape[-1]),
          dtype=tf.float32) * 0.5,
         tf.random.truncated_normal(
           (RESTARTS, self.grid_side, self.grid_side,
            self.patch_size, self.patch_size, self.image_shape[-1]),
           mean=0.5,
           stddev=0.02,
           dtype=tf.float32)
        ], axis=0),
      name='patches')

    # Grid of target confidence starts (assuming zero...)
    self.conf_start = tf.zeros((self.grid_side, self.grid_side))

    self.col_nums = tf.range(self.grid_side, dtype=np.int32) # cols of every row

  def call(self, inputs):
    """For image, return probes of all patch locations, with target confidences.

    Input: [image, target, starter_index] batches of one.
    - starter_index is: 0: for all gray patch, 1..n: for random patches

    Return: [grid of patches, grid of target confidences]
    - Batch size of one.
    - Shapes are:
      - patches grid: (1, g_row, g_col, im_row, im_col, chan)
      - confidences grid: (1, g_row, g_col)
    """
    # Outer tests args, inner does real work.

    # Inputs: split and check
    image, target, starter_index = inputs # batches of 1
    tf.Assert(tf.equal(tf.rank(image), 4), [image.shape]) # for tf.func or eag
    tf.Assert(tf.equal(image.shape[0], 1), [image.shape]) # for tf.func or eag
    tf.Assert(tf.equal(tf.rank(target), 1), [target.shape]) # for tf.func or eag
    tf.Assert(tf.equal(target.shape[0], 1), [target.shape]) # for tf.func or eag

    # Broadcast image
    image = tf.broadcast_to(image, (self.grid_side,) + image.shape[1:])# one img

    return self.call_inner(image, target, starter_index)

  #@debug_call(DEBUG)
  @tf.function
  def call_inner(self, image, target, starter_index):
    """Core loop of probe."""

    # Array to accumalate patch rows, we read/write each row each step
    grid_patches = tf.TensorArray(tf.float32, size=self.grid_side, name='patch')
    grid_patches = grid_patches.unstack(self.patches_start[starter_index])

    # Result confidence grid. Within a step: some rows hold old, some new
    grid_conf = tf.TensorArray(tf.float32, size=self.grid_side, name='conf')
    grid_conf = grid_conf.unstack(self.conf_start)
    highest = tf.math.reduce_max(grid_conf.gather(self.col_nums))
    self.converge.on_train_begin()
    self.last_step.assign(0)

    for step in tf.range(self.max_steps):
      # Update patches, and target confidence grid
      for row_num in tf.range(self.grid_side):
        row = tf.broadcast_to(row_num[tf.newaxis], (self.grid_side,)) # one rowX
        patches = grid_patches.read(row_num) # a batch of grid_side

        # Gradient attack, one step
        with tf.GradientTape(watch_accessed_variables=False) as tape:
          # Loss
          tape.watch(patches)
          loss, logits = self._loss(patches, row, self.col_nums, image, target)

          # Adjust patch w/ gradient, clip to valid
          patches = (patches - tape.gradient(loss, patches)
                     * self.row_epsilon * self.cyclic[step % 10])
          patches = tf.clip_by_value(patches,  0, 1)

        # Update patch_grid and conf_grid, with current row
        grid_patches = grid_patches.write(row_num, patches)
        grid_conf = grid_conf.write(row_num, self.softmax(logits)[:, target[0]])

      self.last_step.assign(step)
      # Check progress
      highest = tf.math.reduce_max(grid_conf.gather(self.col_nums))
      self.converge.on_step_end(step, logs={'conf': highest})
      if self.converge.stop:
        break
    tf.print('\n') # goes to stderr, helps seperate the image step logs

    return (highest,
            self.last_step,
            grid_patches,
            grid_conf.gather(self.col_nums)[tf.newaxis])

  @tf.function
  def _loss(self, patches, rows, cols, # batches of n
            image, target): # batches of 1
    """Return (loss, logits) batches of pasted patches, on self.model. """
    # Broadcast target
    target = tf.broadcast_to(target, (patches.shape[0],))

    # Paste patches in, get logit, get loss
    full = self.paster([patches, image, rows, cols])
    logits = self.model([full, self.sparse_all_ones])
    loss = self.loss_object(target, logits)
    return (loss, logits)


class Converge(tf.keras.callbacks.Callback):
  """Set self.stop if 'conf' stops improving.

  Arguments: cfg.probe_
  - min_delta: Minimum change in confidence
          to qualify as an improvement, i.e. an absolute
          change of less than min_delta, will count as no
          improvement.
  - patience: Number of steps with no improvement
          after which training will be stopped.
  - min_steps: Take at least this many.
  - conf_high: Stop if reached.
  """
  def __init__(self, cfg):
    """Reads cfg.probe_{min_delta, patience, min_steps, conf_high}."""
    super(Converge, self).__init__()
    # Parameters
    self.min_delta = abs(cfg.probe_delta)
    self.patience = cfg.probe_patience
    self.min_steps = cfg.probe_min_steps
    self.conf_high = cfg.probe_conf_high
    self.monitor = 'conf'
    # Variables
    self.best = tf.Variable(-np.Inf)
    self.wait = tf.Variable(0)
    self.last = tf.Variable(-np.Inf)  # DEBUG
    self.stop = tf.Variable(False)

  def on_train_begin(self, logs=None):
    """Reset progress."""
    self.best.assign(-np.Inf)
    self.wait.assign(0)
    self.last.assign(-np.Inf)  # DEBUG
    self.stop.assign(False)

  def on_step_end(self, step, logs=None):
    """Set self.stop if lack progress."""
    # Get current
    current = logs.get(self.monitor)
    if current is None:
      return

    # Update progress or wait
    if tf.greater(current - self.min_delta, self.best):
      self.best.assign(current)
      self.wait.assign(0)
    else:
      # Else: update wait, and set stop
      self.wait.assign_add(1)

    if ((step >= self.min_steps and self.wait >= self.patience) or
        (step >= 10 and current > self.conf_high)):
      if tf.equal(step % 10, 0):
        self.stop.assign(True)

    # Status print
    if DEBUG: # tf.print has little effect on CPU time
      tf.print(
        step,

        ' c:',
        ((current * 100_000) // 1) / 1_000,

        ' c-l:',
        (((current - self.last) * 100_000) // 1) / 1_000,

        'b:',
        ((self.best * 100_000) // 1) / 1_000,

        'c-b:',
        (((current - self.best) * 100_000) // 1) / 1_000,  # wrong after update
        'w:',
        self.wait,

        self.stop,

        end='\n', output_stream=sys.stdout)

    self.last.assign(current)
