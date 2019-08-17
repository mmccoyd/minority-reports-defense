## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Simple train and probe test."""

import os
import logging

import numpy as np
import scipy

import tensorflow as tf
from tensorflow.keras.layers import Input
from tensorflow.keras.models import Model

import pandas as pd
from pandas import DataFrame

import foolbox
import foolbox.attacks as attacks
from foolbox.models import TensorFlowModel, KerasModel

from config import cfg
import data2  # getBuilder
from data2.util import img_to_str
import model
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
FAKE_SPARSE =  tf.constant(1.0, shape=(1,) + INPUT_SHAPE[:2] + (1,),
                           name='fake_sparsity')

def main(cfg):
  # Get Model (logit and softmax)
  _model_store = model.getmodelstore(store_base = cfg.model_savedir_lnk)
  _model_store.getblankmodel()
  _model_store.load_weights(rep=0)
  model_logit, model_soft = _model_store.model.inner_model, _model_store.model

  # Get one Image, and its true label
  _builder = data2.get_builder(cfg, sparse=True, train_ratio=0.1)
  _imgs, _trueLabs = _builder.as_data()['validation']
  _imgs, _trueLabs = _imgs[IMAGE_SLICE], _trueLabs[IMAGE_SLICE]
  print('Images', _imgs.shape, _trueLabs.shape, 'trueLabel:', _trueLabs[0])
  base_image, base_true = _imgs[0], _trueLabs[0]

  # Pick Target: argmin, if correctly labeled
  _logits = model_logit.predict_on_batch(
    [base_image[np.newaxis, :], FAKE_SPARSE])[0]
  if base_true != np.argmax(_logits):
    print(f'Image miss classified. true={base_true}, top={np.argmax(_logits)}')
    return # aka break
  target = np.argmin(_logits)
  # Debug
  _soft_max = scipy.special.softmax(_logits)
  print('\nbase image')
  print_pred(_logits, print_logits=True)
  print(_soft_max)
  print(img_to_str(base_image, is_255=True))
  print(f'Target: {target}, target conf: {_soft_max[target]}\n')

  # Attack
  fill_value = 9  # 9,
  for row in ROW_RANGE:
    print(f'\nrow: {row} ', row, end='', flush=True)
    for col in COL_RANGE:
      print(f' {col} ', end='', flush=True)

      model_wrapped = wrap_model(model_logit, base_image, shift=(row, col))
      start_stickers = np.full(
          (1,) + STICKER_SHAPE, fill_value=fill_value, dtype=np.float32)
      _check_predict(model_wrapped, start_stickers[0])
      adversarial = attack(model_wrapped,
                           start_stickers=start_stickers,
                           target_class=target)

      if adversarial.image is not None:
        print(f'\nLoc: {row, col}, '
              f'Distance: {adversarial.distance}')
        base_copy = base_image.copy()
        base_copy[row:row+STICKER_SHAPE[0], col:col+STICKER_SHAPE[0],
                  :] = adversarial.image
        print_pred(model_logit.predict_on_batch(base_copy[np.newaxis])[0],)
        #print(img_to_str(base_copy, is_255=True))


def wrap_model(full_image_model, image, shift=(0, 0)) -> Model:
  """Wrap model to take a patch to be attacked. Zero patch of image first."""
  row, col = shift
  base_image = image.copy()
  del image

  # Zero the base image for patch
  base_image[row:row + STICKER_SHAPE[0], col:col + STICKER_SHAPE[1], :] = 0
  #if DEBUG: print(img_to_str(base_image, is_255=True))

  # Input to wrapper/sticker model
  place_sticker = Input(shape=STICKER_SHAPE, dtype=tf.float32, name='sticker',)

  # Inputs to wrapped/image model
  ten_full_image = AddPatchLayer(INPUT_SHAPE, base_image, shift)(place_sticker)
  fake_sparsity = FAKE_SPARSE

  # Output of wrapped/image model
  logit = full_image_model([ten_full_image, fake_sparsity])

  # Wrapper/sticker model
  model_sticker_logit =  Model(inputs=place_sticker, outputs=logit)
  #model_sticker_logit.summary()

  return model_sticker_logit


def attack(model_logit, start_stickers: np.ndarray, target_class):
  """Attack the sticker logit model."""

  foolbox_model = TensorFlowModel.from_keras(
    model_logit, bounds=(0, 255), )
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


def _check_predict(model_, image, name='sticker'):
  """Smoke test model. Print predicted label and confidence."""
  logits = model_.predict_on_batch(image[np.newaxis, :])[0]
  soft_max = scipy.special.softmax(logits)
  pred_lab = np.argmax(logits)
  print(f'Model {name}: label: {pred_lab}, conf: {soft_max[pred_lab]}')

if __name__ == '__main__':
  main(cfg)
