## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Check that mnist2_model.make_model works with its various options."""

import numpy as np
import tensorflow as tf

from config import cfg
import data2
import model

SLICE = slice(2, 8)

IMAGE_SHAPE = (28, 28, 1)
STICKER_SHAPE = (10, 10, 1)

def fake_sparse(image_array):
  """Return sparse array of all ones, matching shape of image_array."""
  return np.ones((image_array.shape[:-1] + (1,)))


def main(cfg):
  """Load some data, run though options of model."""

  # Get images, and true labels
  _builder = data2.get_builder(cfg, existing=True, sparse=True)
  imgs, trueLabs = _builder.as_data()['validation']
  imgs, trueLabs = imgs[SLICE], trueLabs[SLICE]
  print('Images:', imgs.shape, 'labs:', trueLabs.shape,
        'trueLabels:', trueLabs)

  model_store = model.getmodelstore(store_base = cfg.model_savedir_lnk)

  ####
  # Full image w/ sparse
  print('\nFull image with sparse')
  g_1 = tf.Graph()
  with g_1.as_default():
    # Model
    model_store.getblankmodel(softmax=False)
    model_store.load_weights(rep=0)
    model_ = model_store.model
    model_store.plot_model(model_, f'model_check_im_w_sparse.png')

    # Predict
    preds = model_.predict_on_batch([imgs, fake_sparse(imgs)])
    pred_labs = np.argmax(preds, axis=1)
    print('Predictions', pred_labs)

  ###
  # Full image w/o sparse
  print('\nFull image without sparse')
  g_2 = tf.Graph()
  with g_2.as_default():

    # Model
    model_store.getblankmodel(softmax=False, expects_sparse=False)
    model_store.load_weights(rep=0)
    model_ = model_store.model
    model_store.plot_model(model_, f'model_check_im_wo_sparse.png')

    # Predict
    preds = model_.predict_on_batch(imgs)
    pred_labs = np.argmax(preds, axis=1)
    print('Predictions', pred_labs)

  ###
  # Sticker image
  print('\nSticker image')
  g_3 = tf.Graph()
  with g_3.as_default():

    # Sticker
    fill_value = 9
    start_stickers = np.full(
            (1,) + STICKER_SHAPE, fill_value=fill_value, dtype=np.float32)

    for image, trueLab in zip(imgs, trueLabs):
      # Model
      shift = (0, 0)
      print('image shape', image.shape)
      model_store.getblankmodel(softmax=False,
                                base_image=image,
                                input_shape=STICKER_SHAPE,
                                shift=shift)
      model_store.load_weights(rep=0)
      model_ = model_store.model
      model_store.plot_model(model_, f'model_check_sticker.png')


      # Predict
      preds = model_.predict_on_batch(start_stickers)
      pred_labs = np.argmax(preds, axis=1)
      print('Predictions', pred_labs)


if __name__ == '__main__':
  main(cfg)
