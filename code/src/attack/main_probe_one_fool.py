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

from foolbox.attacks import PGD, LBFGSAttack
from foolbox.criteria import TargetClassProbability
from foolbox.models import TensorFlowModel, KerasModel

from config import cfg
import data2
from data2.util import cardinality

from tensorflow.python.util import deprecation
deprecation._PRINT_DEPRECATION_WARNINGS = False  # within its but not ours


INPUT_SHAPE = (28, 28, 1)
BATCH_SZ = 32
TRAIN_REPS = 5
EPOCHS = 12

def main(cfg):
  # Image
  builder = data2.get_builder(cfg, sparse=False, train_ratio=0.1)
  #print(f'\n{builder}')
  imgs, trueLabs = builder.as_data()['validation']
  imgs, trueLabs = imgs[:1], trueLabs[:1]
  print('Images', imgs.shape, trueLabs.shape)

  # Model
  model_softmax, model_logit = get_trained_model(builder)

  # Attack
  if True:
    attack(model_softmax, model_logit, imgs)

def attack(model_softmax, model_logit, start_images: np.ndarray,):
  """Attack the model.

  Images and logits are the input and output of the model to attack.
  """
  tf.keras.backend.set_learning_phase(0)

  print('start images', start_images.shape)

  images: tf.Tensor = model_logit.layers[0].input
  logits: tf.Tensor = model_logit.layers[-1].output

  model_fb = TensorFlowModel.from_keras(model_logit, bounds=(0, 255))

  # DEBUG: check model
  preds = model_fb.predictions(start_images[0])
  print(preds, flush=True)

  target_class = 2
  criterion = TargetClassProbability(target_class, p=0.50)

  attack = LBFGSAttack(model_fb, criterion)

  label = np.argmax(model_fb.predictions(start_images[0]))

  adversarial = attack(start_images[0], label=label)

  print(adversarial)

def get_trained_model(builder):
  """Get model and confirm can extract I/O tensors."""

  save_name = os.path.join(cfg.results_base, 'tmp_model')
  if not os.path.exists(save_name):
    rep_acc = []
    for rep in range(TRAIN_REPS):
      model_softmax = make_model(INPUT_SHAPE)
      fit_hist = train(builder, model_softmax)
      rep_acc.append(fit_hist.history['val_acc'][-1] * 100)
    mean, std = np.mean(rep_acc), np.std(rep_acc)
    print(f'Accuracy  mean: {mean:7.3f}  sd: {std:7.3f}')
    model_softmax.save_weights(save_name, save_format='h5')
  else:
    model_softmax = make_model(INPUT_SHAPE)
    model_softmax.load_weights(save_name)
  #model_.summary()

  # Confirm model works
  if False:
    print('Confirm model.')
    model_softmax.evaluate(builder.as_dataset(rep=0,
                                              batch_size=BATCH_SZ)['test'])

  # Peal model layers
  if False:
    for lay in model_softmax.layers:
      print(lay)
      print(lay.input_shape, lay.input)
      print(lay.get_output_shape_at(0), lay.get_output_at(0))
      print()

  # Build and evaluate another model to confirm we can get I/O tensors
  if True:
    print('Confirm model.')
    model2 = Model(
      inputs=model_softmax.layers[0].input,
      outputs=tf_layers.Activation('softmax')(model_softmax.layers[-2].output))
    model2.compile(optimizer='adam', loss='sparse_categorical_crossentropy',
                   metrics=['accuracy'])
    model2.evaluate(builder.as_dataset(rep=0, batch_size=BATCH_SZ)['test'])


  # Build logit model
  model_logit = Model(
    inputs=model_softmax.layers[0].input,
    outputs=model_softmax.layers[-2].output)
  model_logit.compile(optimizer='adam', loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])

  return model_softmax, model_logit

def make_model(input_shape):
  """Return new compiled model."""
  model = tf.keras.models.Sequential([
      # from TF2 MNIST www.tensorflow.org/alpha/tutorials/images/intro_to_cnns
      tf_layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
      tf_layers.MaxPooling2D((2, 2)),
      tf_layers.Conv2D(64, (3, 3), activation='relu'),
      tf_layers.MaxPooling2D((2, 2)),
      tf_layers.Conv2D(64, (3, 3), activation='relu'),
      tf_layers.Flatten(),
      tf_layers.Dense(64, activation='relu'),
      tf_layers.Dense(10),
      tf_layers.Activation('softmax', name='softmax')
  ])
  model.compile(optimizer='adam', loss='sparse_categorical_crossentropy',
                metrics=['accuracy'])
  return model


def train(builder, model_, augment=True):
  """Train the model"""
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
