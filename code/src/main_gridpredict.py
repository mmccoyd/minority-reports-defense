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

from config import TIME_FORMAT, RESULTS_BASE
from config import DEFAULT_GRIDSBASE
from config import DEFAULT_GRIDS_VALIDATION, DEFAULT_GRIDS_ATTACK
from obscure_layer import ObscureLayer
import data
import data.util
import model
import attack.util_attack

PREDS = 'preds'

# Prediction output
#PREDICTION_FILE = 'grids_{0.now}_tr{trim}_rep{rep}_ep{epochs}' # auto adds .npz
PREDICTION_FILE_END = '_grids_{0.now}' # auto adds .npz
PREDICTION_EXTENSION = '.npz' # to find to create symlink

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

  def do_one_experiment(rep) -> None:
    """Predict for one set of models. Save in dict."""
    print('Repeat', rep)

    if args.attacks:
      gen_fact = dataset.load_gen_attacks(rep)
    else:
      gen_fact = dataset.load_gen_factory(rep)

    # Log first few images, to check they are not inverted
    some_imgs, some_labels = next(gen_fact.valid())
    for i, (img, lab) in enumerate(zip(some_imgs, some_labels)):
      print('Image {}, True Label {}'.format(i, lab))
      print(data.util.img_to_str(img))

    # Find predictions with no obscure area
    obscure_layer.set_size(0)
    res_dict['all_pixel{}'.format(rep)] = pred_once(
      gen_fact, rep, 0, 0, all_pixels=True,
    ).astype(np.float16)

    # Attack stuff
    # Find num least confident predictions, pick one as a future attack target
    # While size is 0
    # Let it store to disk
    #attack.util_attack.find_possible_targets(model_soft, rep, cnn_logit,
    #                                         gen_fact, args.models)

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
                     model.ROW_SKIP):
      for col in range(0, cnn_logit.image_size - modelstore.obscure + 1,
                       model.COL_SKIP):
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

    # Get data and generator factory, models and model training info, CNN
    dataset = data.restore(args.attacks if args.attacks else args.model_store)
    modelstore = model.getmodelstore(args.model_store, dataset.name)
    cnn_logit = modelstore.getblankmodel(save=False)

    # Start log
    log = stack.enter_context(
      open(os.path.join(args.model_store, 'pred_log.txt'), 'w'))
    stack.enter_context(redirect_stdout(log))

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

    # Save predictions to file
    np.savez_compressed(os.path.join(args.model_store, 'preds'), **res_dict)

    print('Done.')

def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(add_help=True, description=__doc__)

  parser.add_argument(
    '-model_store',
    default=os.path.join(RESULTS_BASE, model.DEFAULT_STORE_BASE),
    help="Base directory with: [data|cnn].config, models<n> dirs with models.",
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
