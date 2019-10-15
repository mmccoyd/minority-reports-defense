## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Attack model. Simple iterative gradient. A few images at fixed spot."""

import tensorflow as tf
tf.compat.v1.enable_eager_execution()  # Set eager at package before any code

from tensorflow.compat.v1.debugging import assert_equal
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten
import numpy as np

from config import cfg
import data
from data.util import img_to_str
from lib.layer.add_patch_fixed import AddPatchFixed
import model as models
#import prediction

np.set_printoptions(formatter={'float': '{: 0.2f}'.format})

# Data
TRAIN_RATIO = 0.9
DATA_SPARSE = False
NUM_LABELS = 10

BATCH_SIZE = 2

# Attack
PATCH_SIZE = 16
PATCH_SHAPE = (PATCH_SIZE, PATCH_SIZE, 1)
SHIFT = (8, 8)
EPSILON = 0.01 * BATCH_SIZE
EPOCHS = 1000

DEBUG = True

def main(cfg):

  def run_a_batch(patch, # Tensor ?, of (BATCH x occlude x occlude x channel)
                  _base, # np.ndarray ?, of (BATCH x rows x cols x channel)
                  target_lab, #  (BATCH,)
                  ):
    """Probe a batch of images w/ targets."""
    for epoch in range(EPOCHS):
      with tf.compat.v1.GradientTape(watch_accessed_variables=False) as tape:
        tape.watch(patch)

        # Get logits and loss
        logits, full = get_logits(patch, _base)
        loss = loss_object(target_lab, logits)

      # Print prediction
      if epoch % 10 == 0:
        print(f'epoch {epoch}: predict: {np.argmax(logits, axis=1)}, '
              f'softmax: \n{softmax_layer(logits)}')

      # Get gradient, adjust patch, clip
      grads = tape.gradient(loss, patch)
      patch = tf.clip_by_value(patch - grads * EPSILON, 0, 1)

      # Print full image, every few times
      if epoch % 100 == 0:
        print('epoch', epoch)
        for img in full:
          print(img_to_str(img))


  ###
  # Data: Get batchs of images, labels.
  builder = data.get_builder(cfg, existing=True, sparse=DATA_SPARSE)
  data_sets = builder.as_dataset(rep=0, batch_size=BATCH_SIZE)
  eval_data = data_sets['validation']

  ###
  # Base image
  image, true_lab = next(iter(eval_data))    # 4D batch of one images
  image = image.numpy()  # 4D array

  # Targets
  #target_store = prediction.get_target_store(cfg.target_base)# to try
  target_lab = (true_lab + 1) % NUM_LABELS

  if DEBUG:
    print(f'Image shapes: {image.shape} {true_lab.shape} {target_lab.shape}'
          f'type: {type(image)} \n'
          f'True: {true_lab}, Target: {target_lab}')
    for img in image:
      print(img_to_str(img))

  ###
  # Model: on image
  model_store = models.ModelStore(store_base = cfg.model_savedir_lnk)
  model_store.getblankmodel()
  model_store.load_model(rep=0)
  model = model_store.model

  ###
  # Patch
  patch = tf.ones((BATCH_SIZE,) + PATCH_SHAPE, dtype=tf.float32) * 0.1

  ###
  # Model: on patch
  softmax_layer = Activation('softmax', name='softmax') # for status reports
  sparse = np.ones_like(image, dtype=np.float32)
  out_shape = (BATCH_SIZE,) + image.shape[1:]

  # Prep addPatch layer, with images zeroed for patch
  def zero_base(base, shift, size):
    """Return image zeroed at shift for size."""
    row, col = shift
    ret = base.copy()
    ret[:, row:row + size, col:col + size, :] = 0
    return ret
  addPatch = AddPatchFixed(zero_base(image, SHIFT, PATCH_SIZE), shift=SHIFT)

  # Function for patches -> logits
  def get_logits(patch, _base):
    """Get logit from patch. Using fake sparse."""
    full = addPatch(patch)
    return model([full, sparse]), full

  if DEBUG:
    print('Predict sanity check')
    logits, full = get_logits(patch, image)
    print(' softmax:', softmax_layer(logits))
    for img in full:
      print(img_to_str(img))
    print()

  ###
  # Attack
  loss_object = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
  _base = zero_base(image, SHIFT, PATCH_SIZE)

  run_a_batch(patch, _base, target_lab)

if __name__ == '__main__':
  print('Eager execution:', tf.executing_eagerly())
  main(cfg)
  print('Done eager main.')
