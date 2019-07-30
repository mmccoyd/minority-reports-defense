## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Simple train and probe test."""

import os
import logging

import numpy as np
import tensorflow as tf
import scipy

import tensorflow.keras.layers as tf_layers
from tensorflow.keras.models import Model

import pandas as pd
from pandas import DataFrame

import foolbox
import foolbox.attacks as attacks
from foolbox.models import TensorFlowModel, KerasModel

from config import cfg
import data2
from data.util import img_to_str
from model.util import print_pred
from layer.add_patch import AddPatchLayer

pd.set_option('precision', 3)

# Image
INPUT_SHAPE = (28, 28, 1)
IMAGE_SLICE = slice(2, 3)

# Train
BATCH_SZ = 32
TRAIN_REPS = 1
EPOCHS = 1

# Attack
STICKER_SHAPE = (10, 10, 1)
ATT_CONF = 0.7

IMG_SIZE = INPUT_SHAPE[0]  # BUG  48 or 28
PATCH_SIZE = STICKER_SHAPE[0]  #10  # BUG  6 or 8
EDGE_IGNORE = 3
COL_RANGE = range(0 + EDGE_IGNORE, IMG_SIZE - PATCH_SIZE + 1 - EDGE_IGNORE)
ROW_RANGE = range(0 + EDGE_IGNORE, IMG_SIZE - PATCH_SIZE + 1 - EDGE_IGNORE)


def main(cfg):
  # Image
  builder = data2.get_builder(cfg, sparse=False, train_ratio=0.1)
  imgs, trueLabs = builder.as_data()['validation']
  imgs, trueLabs = imgs[IMAGE_SLICE], trueLabs[IMAGE_SLICE]
  print('Images', imgs.shape, trueLabs.shape)

  base_image, base_true = imgs[0], trueLabs[0]

  # Model
  model_logit, model_softmax = get_trained_model(builder)

  # Predictions
  print('base image')
  logits = model_logit.predict_on_batch(base_image[np.newaxis])[0]
  print_pred(logits, print_logits=True)

  soft_max = scipy.special.softmax(logits)
  print(soft_max)

  top_pred = np.argmax(model_logit.predict_on_batch(base_image[np.newaxis])[0])
  if top_pred != base_true:
    print('Image miss classified')
    return # aka break

  print(img_to_str(base_image, is_255=True))

  # Target (argmin)
  target = np.argmin(soft_max)
  print(f'Target:  {target} {soft_max[target]}\n')

  # Attack
  fill_value = 9  # 9,
  for row in ROW_RANGE:
    print(f'\nrow: {row} ', row, end='', flush=True)
    for col in COL_RANGE:
      print(f' {col} ', end='', flush=True)

      adversarial = attack(
        wrap_model(model_logit, base_image, shift=(row, col)),
        start_stickers=np.full(
          (1,) + STICKER_SHAPE, fill_value=fill_value, dtype=np.float32),
        target_class=target,
      )

      if adversarial.image is not None:
        print(f'\nLoc: {row, col}, '
              f'Distance: {adversarial.distance}')
        base_copy = base_image.copy()
        base_copy[row:row+STICKER_SHAPE[0], col:col+STICKER_SHAPE[0],
                  :] = adversarial.image
        print_pred(model_logit.predict_on_batch(base_copy[np.newaxis])[0],)
        #print(img_to_str(base_copy, is_255=True))


def wrap_model(model, image, shift=(0, 0)):
  """Wrap model to take a patch to be attacked. Zeros patch of image first."""
  base_image = image.copy()
  row, col = shift
  base_image[row:row + STICKER_SHAPE[0], col:col + STICKER_SHAPE[0], :] = 0
  #print(img_to_str(base_image, is_255=True))

  place_sticker = tf_layers.Input(shape=STICKER_SHAPE, dtype=tf.float32,
                                  name='sticker',)

  ten_full_image = AddPatchLayer(INPUT_SHAPE, base_image, shift)(place_sticker)
  logit = model(ten_full_image)

  model_sticker_logit =  Model(inputs=place_sticker, outputs=logit)
  return model_sticker_logit


def attack(model_logit, start_stickers: np.ndarray, target_class):
  """Attack the sticker logit model."""

  foolbox_model = TensorFlowModel.from_keras(model_logit, bounds=(0, 255))
  criterion = foolbox.criteria.TargetClassProbability(target_class, p=ATT_CONF)
  attack = attacks.ProjectedGradientDescent(
    foolbox_model,
    criterion=criterion,
    distance=foolbox.distances.Linfinity)

  label = np.argmax(foolbox_model.predictions(start_stickers[0]))
  return  attack(start_stickers[0], label=label, unpack=False,
                 binary_search=False,
                 epsilon=2, stepsize=.1,  # default: .3 and 0.01
                 iterations=40,  # default: 40
                 return_early=False)


def get_trained_model(builder):
  """Get model and confirm can extract I/O tensors."""

  save_name = os.path.join(cfg.results_base, 'tmp_model')
  if not os.path.exists(save_name):
    rep_acc = []
    for rep in range(TRAIN_REPS):
      # Model
      model_logit = make_model(INPUT_SHAPE)
      model_softmax =  Model(
        inputs=model_logit.layers[0].input,
        outputs=tf_layers.Activation('softmax')(model_logit.layers[-1].output))
      model_softmax.compile(optimizer='adam',
                            loss='sparse_categorical_crossentropy',
                            metrics=['accuracy'])
      # Train
      fit_hist = train(builder, model_softmax)
      rep_acc.append(fit_hist.history['val_acc'][-1] * 100)
    mean, std = np.mean(rep_acc), np.std(rep_acc)
    print(f'Accuracy  mean: {mean:7.3f}  sd: {std:7.3f}')
    model_softmax.save_weights(save_name, save_format='h5')

  else:
    model_logit = make_model(INPUT_SHAPE)
    model_logit.load_weights(save_name)
    model_softmax =  Model(
      inputs=model_logit.layers[0].input,
      outputs=tf_layers.Activation('softmax')(model_logit.layers[-1].output))
    model_softmax.compile(optimizer='adam',
                          loss='sparse_categorical_crossentropy',
                          metrics=['accuracy'])

  return model_logit, model_softmax

def make_model(input_shape):
  """Return new logit model."""
  return tf.keras.models.Sequential([
      # from TF2 MNIST www.tensorflow.org/alpha/tutorials/images/intro_to_cnns
      tf_layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
      tf_layers.MaxPooling2D((2, 2)),
      tf_layers.Conv2D(64, (3, 3), activation='relu'),
      tf_layers.MaxPooling2D((2, 2)),
      tf_layers.Conv2D(64, (3, 3), activation='relu'),
      tf_layers.Flatten(),
      tf_layers.Dense(64, activation='relu'),
      tf_layers.Dense(10),
  ])

def train(builder, model_, augment=True):
  """Train model"""
  ds_data = builder.as_dataset(rep=0, batch_size=BATCH_SZ, augment=augment)
  ds_info = builder.info

  train_batches = ds_info.splits['train'].num_examples // BATCH_SZ
  train_ds = (ds_data['train'].prefetch(3))

  test_batches = ds_info.splits['test'].num_examples // BATCH_SZ
  test_ds = (ds_data['test'].prefetch(3))

  return model_.fit(train_ds,
                    steps_per_epoch=train_batches,
                    epochs=EPOCHS,

                    validation_data=test_ds,
                    validation_steps=test_batches,)

if __name__ == '__main__':
  main(cfg)
