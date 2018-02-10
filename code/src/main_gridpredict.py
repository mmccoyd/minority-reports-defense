## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Make grid of softmax predictions based on obscured input and saved models.

Input:
  Predict, by models in ../../results/models/, from either:
  a) restored validation set from saved ratio and train/validation indexes, or
  b) directory of attack images.

Output:
  Store, to ../../results/predicts/, a .npz file with:
  - config: with parameters from train and here
  - true<repeat>: np.uint8, shape: (images,)
  - full_net<repeat>: np.float16 shape: (images, labels)
  - grid<repeat>: np.float16 shape: (images, predict_cols, predict_rows, labels)

Usage:
  Validation images, left over from model training:
  $ python3 -m main_gridpredict

  Attack images, in ../../results/attacks/attacks:
  $ python3 -m main_gridpredict -attacks ../../results/attacks/attacks
"""

import argparse
import configparser
import contextlib
from contextlib import ExitStack, redirect_stdout
import datetime
import os
import os.path

from keras import backend as K
from keras.layers import Input, Activation
from keras.models import Model
import numpy as np
import tensorflow as tf

from config import TIME_FORMAT
from config import DEFAULT_MODELS, MODELS_REPS_DIR
from config import MODEL_ALL_PIXELS, MODEL_OBSCURE
from config import DEFAULT_GRIDSBASE
from config import DEFAULT_GRIDS_VALIDATION, DEFAULT_GRIDS_ATTACK
from obscure_layer import ObscureLayer
import data
import data.util
import model

# Prediction output
#PREDICTION_FILE = 'grids_{0.now}_tr{trim}_rep{rep}_ep{epochs}' # auto adds .npz
PREDICTION_FILE_END = '_grids_{0.now}' # auto adds .npz
PREDICTION_EXTENSION = '.npz' # to find to create symlink

# How many pixels are skipped per iteration
ROW_SKIP = 1
COL_SKIP = 1

# Results of each repeat
TARGET_FILE = os.path.join(MODELS_REPS_DIR, 'targets')

def confidence(_y_true, y_pred):
  """Return confidence of top output label."""
  return tf.reduce_mean(tf.reduce_max(y_pred, axis=1), name='confidence')

def run(args) -> None:
  """Load images. Load saved models, making predictions for each."""

  # pylint: disable=too-many-locals, too-many-statements

  def pred_once(gen_fact, #: GenFactoryBase,
                rep: int,
                row: int, col: int, all_pixels=False) -> np.ndarray:
    """Load for one obscure area and get predictions for all images."""
    # Load weights for this obscure area, set obscure area location
    modelstore.load_model(rep, row, col, all_pixels)
    obscure_layer.set_corner((row, col))

    # Get validation predictions
    my_gen, batches = (gen_fact.valid(as_tuple=True),
                       gen_fact.valid_batches)
    preds = model_soft.predict_generator(my_gen, batches)

    #num_images = gen_fact.valid_batchs * gen_fact.batch_size - unfilled end
    #assert preds.shape == (num_images, 10)
    return preds

  def config_record_array() -> np.ndarray:
    """Return config history as fields of record array."""
    return np.rec.array(
      [(cnn_logit.image_size, cnn_logit.num_channels,
        cnn_logit.num_labels,
        cnn_logit.cnn_name,
        obscure,
        repeats, epochs,
       )],
      dtype=[
        ('image_size', 'i2'), ('image_channels', 'i1'),
        ('num_labels', 'i2'),
        ('cnn_name', 'S10'),
        ('obscure', 'i1'),
        ('repeats', 'i2'), ('epochs', 'i2'),
      ])

  def do_one_experiment(rep) -> None:
    """Predict for one set of models. Save in dict."""
    print('Repeat', rep)

    if args.attacks:
      gen_fact = dataset.load_gen_attacks(rep)
    else:
      gen_fact = dataset.load_gen_factory(rep)

    # Save image ids
    res_dict['perm{}'.format(rep)] = gen_fact.records.id  # save to result dict

    # Save attack meta data
    if args.attacks:
      meta = gen_fact.records[['row', 'col', 'size', 'target']]
      res_dict['attack{}'.format(rep)] = meta

    # Save correct labels
    gen = gen_fact.valid()
    labels = []
    for _batch in range(0, gen_fact.valid_batches):
      labels.extend(next(gen)[1].tolist())
    res_dict['true{}'.format(rep)] = np.asarray(labels, dtype=np.uint8)

    # Log first few images, to check they are not inverted
    some_imgs, some_labels = next(gen_fact.valid())
    for i, (img, lab) in enumerate(zip(some_imgs, some_labels)):
      print('Image {}, True Label {}'.format(i, lab))
      print(data.util.img_to_str(img))

    # Find predictions with no obscure area
    obscure_layer.set_size(0)
    res_dict['full_net{}'.format(rep)] = pred_once(
      gen_fact, rep, 0, 0, all_pixels=True,
    ).astype(np.float16)

    # Set sticker obscure area
    obscure_layer.set_size(modelstore.obscure)

    # Array for predictions
    pred_cols = cnn_logit.image_size - modelstore.obscure + 1
    pred_rows = cnn_logit.image_size - modelstore.obscure + 1
    num_images = gen_fact.valid_batches * gen_fact.batch_size
    preds_grid = np.zeros(
      (pred_cols, pred_rows, num_images, cnn_logit.num_labels), np.float16)

    # Train and predict at each ignore location
    for row in range(0, cnn_logit.image_size - modelstore.obscure + 1,
                     ROW_SKIP):
      for col in range(0, cnn_logit.image_size - modelstore.obscure + 1,
                       COL_SKIP):
        preds_grid[row, col, :, :] = pred_once(gen_fact, rep, row, col)

    # Save predictions, after moving image axis first
    preds_grid = np.moveaxis(preds_grid, 2, 0)
    assert preds_grid.shape == (
      num_images, pred_cols, pred_rows, cnn_logit.num_labels)

    res_dict['grid{}'.format(rep)] = preds_grid


  with ExitStack() as stack:
    # Print time
    args.now = datetime.datetime.now().strftime(TIME_FORMAT)
    print(args.now)

    # Find real model path, not symlink, update it
    args.models = os.path.realpath(args.models)
    _, models_tail = os.path.split(args.models)

    # Find real attack path, not symlink, update it
    if args.attacks is not None:
      args.attacks = os.path.realpath(args.attacks)
      _, attacks_tail = os.path.split(args.attacks)

    # Get data and generator factory, models and model training info, CNN
    dataset = data.restore(args.attacks if args.attacks else args.models)
    modelstore = model.getmodelstore(args.models, dataset.name)
    cnn_logit = modelstore.getnewmodel(save=False)

    # Make predict dir
    os.makedirs(DEFAULT_GRIDSBASE, exist_ok=True)

    # Create output name
    preds = attacks_tail if args.attacks else models_tail
    preds = preds + PREDICTION_FILE_END.format(args)

    # Start log
    log = stack.enter_context(
      open(os.path.join(DEFAULT_GRIDSBASE, preds + '_log.txt'), 'w'))
    stack.enter_context(redirect_stdout(log)) # fix: never exits context

    # Set session for Keras
    sess = stack.enter_context(tf.Session())
    K.set_session(sess)

    # Create obscure layer
    obscure_layer = ObscureLayer(sess, dataset.shape)

    # Model: Softmax prediction
    # Image -> Obscure -> cnn_logit -> softmax
    place_img = Input(shape=cnn_logit.inputshape, name='img')
    lay_drop = obscure_layer(place_img)
    lay_logit = cnn_logit(lay_drop)
    model_soft = Model(inputs=place_img,
                       outputs=Activation('softmax')(lay_logit))

    # Init variables
    init = tf.variables_initializer(var_list=[obscure_layer.mask])
    sess.run(init)

    # Do each experiment
    res_dict = {}
    for rep in [0] if args.attacks else range(modelstore.repeats):
      do_one_experiment(rep)

    # Store config history
    res_dict['config'] = config_record_array()

    # Save config and predictions to file
    #preds = PREDICTION_FILE.format(args, trim=trim, rep=repeats, epochs=epochs)
    np.savez_compressed(os.path.join(DEFAULT_GRIDSBASE, preds), **res_dict)

    # Add symlink to results
    if not args.no_symlink:
      if args.attacks is None:
        link = os.path.join(DEFAULT_GRIDSBASE, DEFAULT_GRIDS_VALIDATION)
      else:
        link = os.path.join(DEFAULT_GRIDSBASE, DEFAULT_GRIDS_ATTACK)
      with contextlib.suppress(FileNotFoundError):
        os.remove(link)
      os.symlink(preds + PREDICTION_EXTENSION, link)

    print('Done.')

def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(add_help=True, description=__doc__)

  parser.add_argument(
    '-models', default=DEFAULT_MODELS,
    help="Base directory with: [data|cnn].config, models<n> dirs with models.",
  )
  parser.add_argument(
    '-no-symlink', action='store_true',
    help="Do not create a symlink from <savebase>/models to the produced"
    " models dir. (default: %(default)s)",
  )
  parser.add_argument(
    '-attacks', metavar='attacks', dest='attacks',
    default=None,
    help="Directory to read attack images from.",
  )

  args = parser.parse_args()
  run(args)
  print('Done gridpredict.') # should go to console, regardless of logging.

if __name__ == '__main__':
  parse_args()
