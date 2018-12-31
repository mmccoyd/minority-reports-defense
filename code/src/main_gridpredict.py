## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Make all_pixel prediction and grid of occluded predictions.

Softmax prediction is fairly cheap,
  so overwrites any existing work and is stored in
  same store_base as images it is done on.

Input:
  Models in ../../results<_GTSRB>/store_base/.
  Images from either:
  a) restored validation set from saved ratio and train/validation indexes, or
  b) directory of attack images.

Output:
  Store, to ../../results/{store_base_foo}/,
  a .npz file with:
  - all_pixel<repeat>: np.float16 shape: (images, labels)
  - grid<repeat>: np.float16 shape: (images, predict_cols, predict_rows, labels)

Usage:
  Validation images, left over from model training:
  $ python3 -m main_gridpredict

  Attack images, in ../../results/store_base_attack:
  $ python3 -m main_gridpredict -use-attacks
"""

import argparse
from contextlib import ExitStack, redirect_stdout
import datetime
import os
import os.path

import tensorflow as tf
import keras
from keras import backend as K
from keras.layers import Input
import numpy as np

try: # import plot_model if not on server
  import pydot
  from keras.utils import plot_model
except ImportError: # otherwise define as no-op
  def plot_model(*args, **kwargs):
    pass

from config import TIME_FORMAT, RESULTS_BASE

import attack
import data
import model
from model.make_prog import make_prog_model
import prediction
from model.util import confidence  # as logging metric to check model
from util.tensor import _d_print

OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore

DEBUG = False

def run(args) -> None:
  """Load images. Load saved models, make predictions for each."""

  # pylint: disable=too-many-locals, too-many-statements

  def pred_once(gen_fact, slice_eval) -> np.ndarray:  #: GenFactoryBase,
    """Load for one obscure area and get predictions for all images."""

    # Sanity check the model and images match
    if False:

      # Measure accuracy as sanity check
      assert softmax_model.metrics_names[1] == 'acc'
      assert softmax_model.metrics_names[2] == 'confidence'
      train_metrics = softmax_model.evaluate_generator(
        gen_fact.get_gen(gen_fact.slice_train, as_tuple=False),
        gen_fact.train_batches)
      val_metrics = softmax_model.evaluate_generator(
        gen_fact.get_gen(slice_eval, as_tuple=False),
        gen_fact.valid_batches)
      print(("Model's accuracy: Train: {t_a:7.5f}, "
             "Validation: {v_a:7.5f},  val con: {v_c:7.5f}\n"
      ).format(t_a=train_metrics[1],
               v_a=val_metrics[1], v_c=val_metrics[2]),
            flush=True)

      # Log a few labels
      gen = gen_fact.get_gen(slice_eval)
      imgs, labs = next(gen)
      print('First batch labels: \n',
            np.array2string(labs[:gen_fact.batch_size],
                            max_line_width=300), flush=True)

    # Get validation predictions
    my_gen, batches = (gen_fact.get_gen(slice_eval),
                       gen_fact.valid_batches)
    preds = softmax_model.predict_generator(my_gen, batches)

    if False:
      # Log a few prediction argmax
      print('First prediction argmaxs: \n',
            np.array2string(preds[:gen_fact.batch_size].argmax(axis=1),
                            max_line_width=300), flush=True)


    #num_images = gen_fact.valid_batchs * gen_fact.batch_size - unfilled end
    #assert preds.shape == (num_images, 10)
    return preds

  def do_one_experiment(rep) -> None:
    """Predict for one set of models. Save in dict."""
    with predstore.create_repetition(rep):

      # Get image source from saved dataset or attack_store
      if attackstore:
        gen_fact = attackstore.load_gen_attacks(rep)
        slice_eval = gen_fact.slice_whole
      else:
        gen_fact = dataset.load_gen_factory(rep)
        slice_eval = gen_fact.slice_valid
      if DEBUG:
        # Log some images, to check they aren't inverted or mislabeled
        gen_fact.debug_check_gen(gen_fact.get_gen(slice_eval),
                                 log_dir=log_dir,
                                 log_name='pred_debug_images.txt')

      # Find predictions with all pixels
      sparse_ref.use_mask(False)
      modelstore.load_model(rep, all_pixels=True)
      all_pixel = pred_once(gen_fact, slice_eval).astype(np.float16)

      # Array for predictions
      pred_cols = occluding_model.image_size - modelstore.obscure + 1
      pred_rows = occluding_model.image_size - modelstore.obscure + 1
      num_images = gen_fact.valid_batches * gen_fact.batch_size
      preds_grid = np.zeros(
        (pred_cols, pred_rows, num_images, occluding_model.num_labels),
        np.float16)

      # Find predicts at each obscure location
      sparse_ref.use_mask(True)
      modelstore.load_model(rep, all_pixels=False)
      for row in range(0, occluding_model.image_size - modelstore.obscure + 1,
                       model.ROW_SKIP):
        print('\nrow {}: '.format(row), end='', flush=True)
        for col in range(0, occluding_model.image_size - modelstore.obscure + 1,
                         model.COL_SKIP):
          corner_ref.update(True, (row, col))
          preds_grid[row, col, :, :] = pred_once(gen_fact, slice_eval)
          print('.', end='', flush=True)
      print('')

      # Save predictions, after moving image axis first
      grid = np.moveaxis(preds_grid, 2, 0)
      assert grid.shape == (
        num_images, pred_cols, pred_rows, occluding_model.num_labels)
      predstore.save_pred(
        rep,
        names=gen_fact.get_names(slice_eval)[:num_images],
        all_pixel=all_pixel, grid=grid)

  with ExitStack() as stack:

    # Save and print time
    args.now = datetime.datetime.now().strftime(TIME_FORMAT)
    print(args.now)

    # Start log file
    log_dir = args.store_base_attack if args.use_attacks else args.model_base
    log = stack.enter_context(
      open(os.path.join(log_dir, 'pred_log_main.txt'), 'w'))
    stack.enter_context(redirect_stdout(log)) # fix: never exit context

    # Set session for Keras
    sess = stack.enter_context(tf.Session())
    K.set_session(sess)

    # Get dataset and model store, with dataset info and trained models
    dataset = data.restore_store(args.store_base) # initially for shape
    modelstore = model.getmodelstore(args.model_base, dataset.name)

    # Create prediction store, and if needed, get attack store.
    if args.use_attacks:
      attackstore = attack.get_store(args.store_base_attack)
      predstore = prediction.get_store(args.store_base_attack)
    else:
      attackstore = None
      predstore = prediction.get_store(args.model_base)

    # TODO
    # Fake 1
    #preds_fake = GridPredLayer(cnn_logit, modelstore.obscure)(place_image)
    # Fake 2
    #preds_model = make_predgrid_model(cnn_logit, 7, 1, 10)
    #lay_preds = preds_model([place_image, lay_sparse])
    #_d_print(lay_preds, 'lay_preds')

    # Input placeholders
    place_image = Input(shape=dataset.shape, name='image')

    # Program and CNN models
    corner_ref, sparse_ref, cnn_logit, occluding_model, softmax_model  = (
      make_prog_model(sess, modelstore,
                      dataset.shape, dataset.num_labels,
                      modelstore.obscure,
                      place_image,
                      save_model=False))
    softmax_model.compile(loss=keras.losses.sparse_categorical_crossentropy,
                          optimizer=OPTIMIZER, metrics=['accuracy', confidence])

    # Init tensorflow variables, plot architechure
    #init = tf.variables_initializer(var_list=[obscure_layer.mask])
    #sess.run(init)

    # Debug: Plot models, as graphic and text
    plot_model(cnn_logit, to_file='model_plot_cnn.png', show_shapes=True)
    plot_model(occluding_model, to_file='model_plot_occlude.png',
               show_shapes=True)
    softmax_model.summary()

    # Do each experiment
    for rep in [0] if args.use_attacks else range(modelstore.repeats):
      do_one_experiment(rep)

    print('Done.')

def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(add_help=True, description=__doc__)

  parser.add_argument(
    '-store_base',
    default=os.path.join(RESULTS_BASE, model.DEFAULT_STORE_BASE),
    help="Base directory with: [data|cnn].config, models<n> dirs with models."
         " (default: %(default)s)",
  )
  parser.add_argument(
    '-store_base_attack',
    default=os.path.join(RESULTS_BASE, attack.DEFAULT_STORE_BASE_ATTACK),
    help="Base directory with attack images, and to store their predictions."
         " None means to use validation images."
         " (default: %(default)s)",
  )
  parser.add_argument(
    '-use-attacks', action='store_true',
    help="Use attack images in -store_base_attack."
         " (default: %(default)s)",
  )

  args = parser.parse_args()
  args.model_base = os.path.join(args.store_base, 'model_base')

  run(args)
  print('Done gridpredict.') # should go to console, regardless of logging.

if __name__ == '__main__':
  parse_args()
