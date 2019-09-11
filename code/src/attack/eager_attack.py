## Copyright (C) 2109 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Attack model. Simple iterative gradient attacks."""

import tensorflow as tf
from tensorflow.compat.v1.debugging import assert_equal
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten
import numpy as np

from config import cfg
import data2
import model as models
from layer.add_patch import AddPatch
from data2.util import img_to_str

np.set_printoptions(formatter={'float': '{: 0.2f}'.format})

# Data
TRAIN_RATIO = 0.1  # fake
DATA_SPARSE = False
NUM_LABELS = 10

BATCH_SIZE = 2

# Attack
PATCH_SIZE = 16
PATCH_SHAPE = (PATCH_SIZE, PATCH_SIZE, 1)
SHIFT = (8, 8)
EPSILON = 0.01
EPOCHS = 40

DEBUG = True

def main(cfg):

  ###
  # Data: Get batchs of images, labels.
  builder = data2.get_builder(cfg, existing=True, train_ratio=TRAIN_RATIO,
                              sparse=DATA_SPARSE)
  data_sets = builder.as_dataset(rep=0, batch_size=BATCH_SIZE)
  eval_data = data_sets['validation']
  if DEBUG:
      pass #print('Data: Builder', builder)

  ###
  # Base image
  image, true_lab = next(iter(eval_data))    # 4D batch of one images
  target_lab = true_lab + 1 % NUM_LABELS
  image = image.numpy()  # 4D array
  if DEBUG:
    print(f'Image shapes: {image.shape} {true_lab.shape} {target_lab.shape}'
          f'type: {type(image)} \n'
          f'True: {true_lab}, Target: {target_lab}')
    for img in image:
      print(img_to_str(img))

  ###
  # Model: on image
  model_store = models.getmodelstore(store_base = cfg.model_savedir_lnk)
  model_store.getblankmodel()
  model_store.load_weights(rep=0)
  model = model_store.model
  if DEBUG:
    pass #model.summary()

  ###
  # Patch
  patch = tf.ones((BATCH_SIZE,) + PATCH_SHAPE, dtype=tf.float32) * 0.01
  if DEBUG:
    print('patch:', type(patch), patch.shape)

  ###
  # Model: on patch
  softmax_layer = Activation('softmax', name='softmax') # for status reports
  sparse = np.ones_like(image, dtype=np.float32)
  out_shape = (BATCH_SIZE,) + image.shape[1:]

  def zero_base(base, shift, size):
    """Return image zeroed at shift for size."""
    row, col = shift
    ret = base.copy()
    ret[:, row:row + size, col:col + size, :] = 0
    return ret

  addPatch = AddPatch(zero_base(image, SHIFT, PATCH_SIZE), shift=SHIFT)

  def get_logits(patch, base):
    """Get logit from patch. Using fake sparse."""
    if False:
      idx = tf.where(tf.not_equal(patch, 0))
      stick_on = tf.SparseTensor(idx, tf.gather_nd(patch, idx), out_shape)
      stick_on = tf.sparse.to_dense(stick_on)
      stick_on = tf.roll(stick_on, shift=SHIFT, axis=(1, 2))
      full = tf.add(stick_on, base)
    else:
      full = addPatch(patch)

    return model([full, sparse]), full

  if DEBUG:
    logits, full = get_logits(patch, image)
    print('Predict sanity check', softmax_layer(logits))
    for img in full:
      print(img_to_str(img))
    print()

  ###
  # Attack
  loss_object = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
  base = zero_base(image, SHIFT, PATCH_SIZE)
  for epoch in range(EPOCHS):
    with tf.compat.v1.GradientTape(watch_accessed_variables=False) as tape:
      tape.watch(patch)

      # Get logits and loss
      logits, full = get_logits(patch, base)
      loss = loss_object(target_lab, logits)

    # Print prediction
    print(f'Predict: {np.argmax(logits, axis=1)}, '
          f'softmax: {softmax_layer(logits)}')

    # Get gradient, adjust patch, clip
    grads = tape.gradient(loss, patch)
    patch = tf.clip_by_value(patch - grads * EPSILON, 0, 1)

    # Print full image, every few times
    if epoch % 10 == 0:
      for img in full:
        print(img_to_str(img))

if __name__ == '__main__':
  print('Eager execution:', tf.executing_eagerly())
  main(cfg)
  print('Done eager main.')
