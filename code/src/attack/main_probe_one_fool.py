## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Simple train and probe test."""

import os

import numpy as np
import tensorflow as tf
import tensorflow.keras.layers as tf_layers
from tensorflow.keras.models import Model
from tensorflow.python.util import deprecation

import pandas as pd
from pandas import DataFrame

import foolbox
from foolbox.attacks import PGD, LBFGSAttack, IterativeGradientAttack
from foolbox.criteria import TargetClassProbability
from foolbox.models import TensorFlowModel, KerasModel

from config import cfg
import data2
from data.util import img_to_str
from model.util import print_pred

deprecation._PRINT_DEPRECATION_WARNINGS = False  # within its but not ours

pd.set_option('precision', 3)


INPUT_SHAPE = (28, 28, 1)
STICKER_SHAPE = (15, 15, 1)
BATCH_SZ = 32
TRAIN_REPS = 2
EPOCHS = 1

def main(cfg):
  # Image
  builder = data2.get_builder(cfg, sparse=False, train_ratio=0.1)
  #print(f'\n{builder}')
  imgs, trueLabs = builder.as_data()['validation']
  imgs, trueLabs = imgs[:1], trueLabs[:1]
  print('Images', imgs.shape, trueLabs.shape)

  # Model
  model_logit, model_softmax = get_trained_model(builder)

  # Attack
  attack(model_logit, model_softmax, imgs)

def attack(model_logit, model_softmax, start_images: np.ndarray,):
  """Attack the model."""
  print('Start images', start_images.shape)

  model_fb = TensorFlowModel.from_keras(model_logit, bounds=(0, 255))

  # DEBUG: start image/model
  print('Benign')
  print(img_to_str(start_images[0]))
  print_pred(model_fb.predictions(start_images[0]))

  target_class = 2
  criterion = TargetClassProbability(target_class, p=0.7)

  attack = PGD(model_fb, criterion)

  label = np.argmax(model_fb.predictions(start_images[0]))

  adversarial = attack(start_images[0], label=label)

  # DEBUG: result
  print('\nAttack')
  print(img_to_str(adversarial))
  print_pred(model_fb.predictions(adversarial))
  print('\nOur model')
  print_pred(model_logit.predict_on_batch(adversarial[np.newaxis])[0])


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
