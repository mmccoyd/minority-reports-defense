## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Probe all patch locations for attack, for one image and target."""

import numpy as np
import pandas as pd
from pandas import DataFrame
import tensorflow as tf
from tensorflow.keras.layers import Activation
from tensorflow.keras.losses import SparseCategoricalCrossentropy

from lib.layer.paste_patch import PastePatch
from lib.util.tensor import debug_build, debug_call, debug_compute

DEBUG = False

class Probe(object):
  """Probe.

  Built like a layer, but not one yet.

  TODO: start patches as cuts from image, instead of solid gray.
  """
  def __init__(self, model, patch_size: int, steps: int,
               epsilon: float =  0.01,
               conf: float = 0.5):
    """Store args.

    args:
    - model: takes [image, sparsity]. We stub out sparsity with all ones.
    - patch_size: length of side
    - steps: number of steps of PGD
    - epsilon: base step for each patch
    - conf:t confidence want attack to exceed
    """
    # Args
    self.model = model
    self.patch_size = patch_size
    self.steps = steps
    self.epsilon = epsilon
    self.conf = conf

    # Helpers
    self.paster = PastePatch()
    self.loss_object = SparseCategoricalCrossentropy(from_logits=True)
    self.softmax = Activation('softmax', name='softmax') # debug

  @debug_build(DEBUG)
  def build(self, input_shape):
    # Split args
    assert isinstance(input_shape, list), 'Expect [image, target], batch of one'
    self.image_shape, _target = input_shape

    # Array to fake sparse, batch of one
    self.sparse_all_ones = tf.Variable(
      tf.ones((1,) + self.image_shape[1:3] + (1,), dtype=tf.float32))
    if DEBUG:
      print('Probe: sparse_all_ones', self.sparse_all_ones.shape)

    self.grid_side = self.image_shape[1] - self.patch_size + 1
    self.row_epsilon = self.epsilon * self.grid_side

    # Grid of patches
    self.patches_start = tf.constant(
      tf.ones(
        (self.grid_side, self.grid_side,
         self.patch_size, self.patch_size, self.image_shape[-1]),
        dtype=tf.float32) * 0.5,
      name='patches')

    # Grid of target confidence starts (assuming zero...)
    self.conf_start = tf.zeros((self.grid_side, self.grid_side))

    self.col_nums = tf.range(self.grid_side, dtype=np.int32) # cols of every row

  #@debug_call(DEBUG)
  @tf.function
  def call(self, inputs):
    """For image, return probes of all patch locations, with target confidences.

    Input: [image, target] batches of one.

    Return: [grid of patches, grid of target confidences]
    - Batch size of one.
    - Shapes are:
      - patches grid: (1, g_row, g_col, im_row, im_col, chan)
      - confidences grid: (1, g_row, g_col)
    """
    # Inputs
    image, target = inputs # batches of 1
    tf.Assert(tf.equal(tf.rank(image), 4), [image.shape]) # for tf.func or eag
    tf.Assert(tf.equal(image.shape[0], 1), [image.shape]) # for tf.func or eag
    tf.Assert(tf.equal(tf.rank(target), 1), [target.shape]) # for tf.func or eag
    tf.Assert(tf.equal(target.shape[0], 1), [target.shape]) # for tf.func or eag

    # Probe
    image = tf.broadcast_to(image, (self.grid_side,) + image.shape[1:])# one img

    # Array to accumalate patch rows, we read/write each row each step
    grid_patches = tf.TensorArray(tf.float32, size=self.grid_side, name='patch')
    grid_patches = grid_patches.unstack(self.patches_start)

    # Result confidence grid. Within a step: some rows hold old, some new
    grid_conf = tf.TensorArray(tf.float32, size=self.grid_side, name='conf')
    grid_conf = grid_conf.unstack(self.conf_start)

    for step in tf.range(self.steps):
      # Update patches, and target confidence grid
      for row_num in tf.range(self.grid_side):
        row = tf.broadcast_to(row_num[tf.newaxis], (self.grid_side,)) # one rowX
        patches = grid_patches.read(row_num) # a batch of grid_side

        # Gradient attack, one step
        with tf.GradientTape(watch_accessed_variables=False) as tape:
          # Loss
          tape.watch(patches)
          loss, logits = self._loss(patches, row, self.col_nums, image, target)

          # Gradient, adjust patch, clip to valid
          grads = tape.gradient(loss, patches)
          patches = patches - grads * self.row_epsilon
          patches = tf.clip_by_value(patches,  0, 1)

        # Update row in patch_grid and conf_grid
        grid_patches = grid_patches.write(row_num, patches)
        grid_conf = grid_conf.write(row_num, self.softmax(logits)[:, target[0]])

      ###
      # Sumarize step
      if False: #DEBUG:
        # Print prediction grid
        print(f'step {step}:  '
              f' target conf: \n{DataFrame(grid_conf_cur.numpy())}')

      # Print highest confidence
      if True:
        highest = tf.math.reduce_max(grid_conf.gather(self.col_nums))
        #tf.print('{0:.3f} '.format(highest), end='')
        tf.print(((highest * 1000) // 1) / 1000, end=' ')

      # Print new line every 20
      #mod = step % tf.constant(2)
      #tf.print(mod)
      #zero = tf.constant(0)
      #tf.cond(mod  == zero, lambda: tf.print('next'), lambda: 3)

    return (grid_patches,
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
