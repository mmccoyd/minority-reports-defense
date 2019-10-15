## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Simple train and probe test."""

THIS IS BROKEN. Some old work as of ~Sept on foolbox + updates other own code...

import os
import logging

import foolbox
import foolbox.attacks as attacks
from foolbox.models import TensorFlowModel, TensorFlowEagerModel, KerasModel
import numpy as np
import pandas as pd
from pandas import DataFrame
import scipy
import tensorflow as tf
from tensorflow.keras.layers import Input
from tensorflow.keras.models import Model

from config import cfg
import data
from data.util import img_to_str
import model
from model.util import print_pred
from lib.layer.add_patch import AddPatch

pd.set_option('precision', 3)

# Image
INPUT_SHAPE = (28, 28, 1)
IMAGE_SLICE = slice(2, 3)

# Sticker
STICKER_SHAPE = (18, 18, 1)
ATT_CONF = 0.7
fill_value = 9  # 9,
start_sticker = np.full(
  STICKER_SHAPE, fill_value=fill_value, dtype=np.float32)

# Attack positions
_IMG_SIZE = INPUT_SHAPE[0]  # BUG  48 or 28
_PATCH_SIZE = STICKER_SHAPE[0]  #10  # BUG  6 or 8
_EDGE_IGNORE = 0
COL_RANGE = range(0 + _EDGE_IGNORE, _IMG_SIZE - _PATCH_SIZE + 1 - _EDGE_IGNORE)
ROW_RANGE = range(0 + _EDGE_IGNORE, _IMG_SIZE - _PATCH_SIZE + 1 - _EDGE_IGNORE)

PATCH_ATTACK = False

def main(cfg):
  model_store = model.ModelStore(store_base = cfg.model_savedir_lnk)

  # Get image, and true label
  _builder = data.get_builder(cfg, existing=True, sparse=True)
  _imgs, _trueLabs = _builder.as_data()['validation']
  _imgs, _trueLabs = _imgs[IMAGE_SLICE], _trueLabs[IMAGE_SLICE]
  print('Images', _imgs.shape, _trueLabs.shape, 'trueLabel:', _trueLabs[0])
  base_image, base_true = _imgs[0], _trueLabs[0]

  # Pick Target:
  target = (base_true + 1) % 10

  # Get Model (logit)
  model_store.getblankmodel(
    softmax=False,  # Always False, as foolbox prefers logits
    expects_sparse=False,  # Always False, as foolbox just deals with one input
    base_image=base_image if PATCH_ATTACK else None,
    input_shape=STICKER_SHAPE if PATCH_ATTACK else INPUT_SHAPE,
  )
  model_store.load_model(rep=0)
  model_ = model_store.model
  #model_store.plot_model()
  model_.summary()

  # Start image
  if not PATCH_ATTACK:
     start_sticker = base_image
  _check_predict(model_, start_sticker)

  # Attack
  adversarial = attack(model_,
                       start_sticker=start_sticker,
                       target_class=target)

  # Check result
  if adversarial.image is not None:
    print(f'Distance: {adversarial.distance}')
    base_copy = base_image.copy()
    #base_copy[row:row+STICKER_SHAPE[0], col:col+STICKER_SHAPE[0],
    #          :] = adversarial.image
    #print_pred(model_.predict_on_batch(base_copy[np.newaxis])[0],)
    #print(img_to_str(base_copy, is_255=True))

def attack(model_logit, start_sticker: np.ndarray, target_class):
  """Attack the sticker logit model."""
  #foolbox_model = TensorFlowModel.from_keras(model_logit, bounds=(0, 255))
  #foolbox_model = TensorFlowModel(model_logit.layers[0].input,
  #                                model_logit.layers[-1].output,
  #                                bounds=(0, 255))
  foolbox_model = TensorFlowEagerModel(model_logit, bounds=(0, 255))


  criterion = foolbox.criteria.TargetClassProbability(target_class, p=ATT_CONF)
  attack = attacks.ProjectedGradientDescent(
    foolbox_model,
    criterion=criterion,
    distance=foolbox.distances.Linfinity)

  label = np.argmax(foolbox_model.predictions(start_sticker))
  return  attack(start_sticker, label=label, unpack=False,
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
  print('Eager execution:', tf.executing_eagerly())
  main(cfg)
