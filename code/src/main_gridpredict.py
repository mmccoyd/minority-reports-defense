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

from contextlib import ExitStack, redirect_stdout
import os

import tensorflow as tf
import tensorflow.keras
from tensorflow.keras import backend as K
from tensorflow.keras.layers import Input
import numpy as np

from config import cfg

import attack
import data
import model
from model.make_prog import make_prog_model
import prediction
from model.util import confidence  # as logging metric to check model
from util.tensor import _d_print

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
    dataset_valid = gen_fact.get_dataset(slice_eval).repeat()
    iter_valid = dataset_valid.make_initializable_iterator()
    sess.run(iter_valid.initializer)

    preds = softmax_model.predict(
      iter_valid,
      steps=gen_fact.valid_batches)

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
        gen_fact = dataset.get_gen_factory(rep)
        slice_eval = gen_fact.slice_valid
      if DEBUG:
        # Log some images, to check they aren't inverted or mislabeled
        gen_fact.debug_check_gen(gen_fact.get_gen(slice_eval),
                                 log_dir=log_dir,
                                 log_name='pred_debug_images.txt')

      # Find predictions with all pixels
      modelstore.load_model(rep, all_pixels=True)
      all_pixel = pred_once(gen_fact, slice_eval).astype(np.float16)

      # Find predictions with occlude trained
      #sparse_ref.use_mask(False)
      modelstore.load_model(rep, all_pixels=False)
      occlude_trained = pred_once(gen_fact, slice_eval).astype(np.float16)

      # Array for predictions
      pred_cols = cnn_logit.image_size - modelstore.occlude + 1
      pred_rows = cnn_logit.image_size - modelstore.occlude + 1
      num_images = gen_fact.valid_batches * gen_fact.batch_size
      preds_grid = np.zeros(
        (pred_cols, pred_rows, num_images, cnn_logit.num_labels),
        np.float16)

      # Find predicts at each obscure location
      #sparse_ref.use_mask(True)
      modelstore.load_model(rep, all_pixels=False)
      for row in range(0, cnn_logit.image_size - modelstore.occlude + 1,
                       model.ROW_SKIP):
        print('\nrow {}: '.format(row), end='', flush=True)
        for col in range(0, cnn_logit.image_size - modelstore.occlude + 1,
                         model.COL_SKIP):
          #corner_ref.update(True, (row, col))
          preds_grid[row, col, :, :] = pred_once(gen_fact, slice_eval)
          print('.', end='', flush=True)
      print('')

      # Save predictions, after moving image axis first
      grid = np.moveaxis(preds_grid, 2, 0)
      assert grid.shape == (
        num_images, pred_cols, pred_rows, cnn_logit.num_labels)
      predstore.save_pred(
        rep,
        names=gen_fact.get_names(slice_eval)[:num_images],
        all_pixel=all_pixel,
        occlude_trained=occlude_trained,
        grid=grid)

  def prep():
    """Create, complile, graph and return models."""
    # Session prep
    sess = tf.Session()
    K.set_session(sess)

    # Make models, compile
    cnn_logit, softmax_model = make_prog_model(modelstore,
                                               place_image, place_sparse)
    softmax_model.compile(
      optimizer=tensorflow.keras.optimizers.Adadelta(),
      loss=tensorflow.keras.losses.sparse_categorical_crossentropy,
    )

    # Debug: Log model as text
    softmax_model.summary()

    return (sess, cnn_logit, softmax_model)

  with ExitStack() as stack:
    # Pick log location
    log_dir = os.path.join(
      cfg.results_base,
      cfg.store_base_attack if args.use_attacks else cfg.model_base)

    # Start log file
    log = stack.enter_context(open(os.path.join(log_dir,
                                                'pred_log_main.txt'), 'w'))
    stack.enter_context(redirect_stdout(log)) # fix: never exit context

    # Get dataset, as image source
    dataset = data.restore_store(os.path.join(cfg.results_base, cfg.store_base))

    # Get model store, to read saved models
    modelstore = model.getmodelstore(cfg.model_savedir_lnk)

    # Create prediction store, and if needed, get attack store.
    if args.use_attacks:
      attackstore = attack.get_store(
        os.path.join(cfg.results_base, cfg.store_base_attack))
      predstore = prediction.get_store(
        os.path.join(cfg.results_base, cfg.store_base_attack))
    else:
      attackstore = None
      predstore = prediction.get_store(cfg.model_savedir_lnk)

    for rep in [0] if cfg.use_attacks else range(modelstore.repeats):
      # Input placeholders
      place_image = Input(shape=dataset.shape, name='image')
      place_sparse = Input(shape=dataset.shape[:2] + (1,), name='sparse')

      # Program and CNN models
      (sess, cnn_logit, softmax_model) = prep()

      # Do each experiment
      do_one_experiment(rep)

  print('Done gridpredict.') # should go to console, regardless of logging.

if __name__ == '__main__':
  # Run with loaded cfg
  run(cfg)
  print('Done grid predict.')
