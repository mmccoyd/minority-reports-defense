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

np.set_printoptions(formatter={'float': '{: 0.2f}'.format})

TRAIN_RATIO = 0.1  # fake
DATA_SPARSE = False
NUM_LABELS = 10

BATCH_SIZE = 1
EPSILON = 0.01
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
  # Model
  model_store = models.getmodelstore(store_base = cfg.model_savedir_lnk)
  model_store.getblankmodel(
    #softmax=True,  # Always False, as foolbox prefers logits
    #expects_sparse=DATA_SPARSE, # Always False, foolbox deals with one input
  )
  model_store.load_weights(rep=0)
  model = model_store.model
  if DEBUG:
    pass #model.summary()


  def get_logits(image):
    """Get logit from image. Using fake sparse."""
    return model([image * sparse + base, sparse])


  ###
  # Attack
  loss_object = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

  softmax_layer = Activation('softmax', name='softmax')

  image, true_lab = next(iter(eval_data))
  target_lab = true_lab + 1 % NUM_LABELS
  print(f'Image '
        f'shapes: {image.shape} {true_lab.shape} {target_lab.shape}'
        f'type: {type(image)} '  )
  print(f'True: {true_lab[0]}, Target: {target_lab[0]}')

  sparse = np.ones_like(image, dtype=np.float32)
  base = np.zeros_like(image, dtype=np.float32)


  for _ in range(40):
    with tf.compat.v1.GradientTape(watch_accessed_variables=False) as tape:
      tape.watch(image)

      # Get logits and loss
      logits = get_logits(image)
      loss = loss_object(target_lab, logits)
      assert_equal(logits.shape, (BATCH_SIZE, NUM_LABELS))

    # Print prediction
    softmax = softmax_layer(logits)
    print(f'Predict: {np.argmax(softmax)}, softmax: {softmax}')

    # Get gradient
    grads = tape.gradient(loss, image)
    assert_equal(grads.shape, image.shape)

    image = image - grads * EPSILON









if __name__ == '__main__':
  print('Eager execution:', tf.executing_eagerly())
  main(cfg)
  print('Done eager main.')
