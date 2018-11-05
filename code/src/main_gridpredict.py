## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Make grid of softmax predictions based on obscured input and saved models.

Prediction is fairly cheap, so overwrites any existing work and is stored in
  same store_base as images it is done on.

Input:
  Models in ../../results<_GTSRB>/store_base/.
  Images from either:
  a) restored validation set from saved ratio and train/validation indexes, or
  b) directory of attack images.

Output:
  Store, to ../../results/{store_base_foo}/, a .npz file with:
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

from keras import backend as K
from keras.layers import Input, Activation, Multiply
from keras.models import Model
try: # import plot_model if not on server
  import pydot
  from keras.utils import plot_model
except ImportError: # otherwise define as no-op
  def plot_model(*args, **kwargs):
    pass
import numpy as np
import tensorflow as tf

from config import TIME_FORMAT, RESULTS_BASE, RESULTS_BASE_GTSRB
#RESULTS_BASE = RESULTS_BASE_GTSRB   # HACK
import attack
import data
import data.util
from layer.corner import CornerLayer
from layer.sparse import SparseLayer
from layer.true import TrueLayer
#TODO from layer.gridpred import GridPredLayer
#TODO from model.model_makegrid import make_predgrid_model
import model
import prediction
from util.tensor import _d_print

def run(args) -> None:
  """Load images. Load saved models, making predictions for each."""

  # pylint: disable=too-many-locals, too-many-statements

  def pred_once(gen_fact) -> np.ndarray:  #: GenFactoryBase,
    """Load for one obscure area and get predictions for all images."""
    # Get validation predictions
    my_gen, batches = (gen_fact.get_gen(gen_fact.slice_valid),
                       gen_fact.valid_batches)
    preds = model_soft.predict_generator(my_gen, batches)

    #num_images = gen_fact.valid_batchs * gen_fact.batch_size - unfilled end
    #assert preds.shape == (num_images, 10)
    return preds

  def do_one_experiment(rep) -> None:
    """Predict for one set of models. Save in dict."""
    with predstore.create_repetition(rep):
      # Get images from dataset or attack_store
      if attackstore:
        gen_fact = attackstore.load_gen_attacks(rep)
      else:
        gen_fact = dataset.load_gen_factory(rep)

      # Log first few images, to check they are not inverted
      some_imgs, some_labels = next(gen_fact.get_gen(gen_fact.slice_valid))
      for i, (img, lab) in enumerate(zip(some_imgs, some_labels)):
        print('Image {}, True Label {}'.format(i, lab))
        print(data.util.img_to_str(img))

      # Find predictions with all pixels
      sparse_ref.use_mask(True)
      modelstore.load_model(rep, 0, 0, all_pixels=True)
      all_pixel = pred_once(gen_fact).astype(np.float16)

      # Array for predictions
      pred_cols = cnn_logit.image_size - modelstore.obscure + 1
      pred_rows = cnn_logit.image_size - modelstore.obscure + 1
      num_images = gen_fact.valid_batches * gen_fact.batch_size
      preds_grid = np.zeros(
        (pred_cols, pred_rows, num_images, cnn_logit.num_labels), np.float16)

      # Find predicts at each obscure location
      sparse_ref.use_mask(True)
      modelstore.load_model(rep, 0, 0, all_pixels=False)
      for row in range(0, cnn_logit.image_size - modelstore.obscure + 1,
                       model.ROW_SKIP):
        print('\nrow {}: '.format(row), end='', flush=True)
        for col in range(0, cnn_logit.image_size - modelstore.obscure + 1,
                         model.COL_SKIP):
          corner_ref.update(True, (row, col))
          preds_grid[row, col, :, :] = pred_once(gen_fact)
          print('.', end='', flush=True)
      print('')

      # Save predictions, after moving image axis first
      grid = np.moveaxis(preds_grid, 2, 0)
      assert grid.shape == (
        num_images, pred_cols, pred_rows, cnn_logit.num_labels)
      predstore.save_pred(rep, all_pixel, grid)

  with ExitStack() as stack:
    # Print time, start log
    args.now = datetime.datetime.now().strftime(TIME_FORMAT)
    print(args.now)

    # Start log file
    log_dir = args.store_base_attack if args.use_attacks else args.store_base
    log = stack.enter_context(
      open(os.path.join(log_dir, 'pred_log_main.txt'), 'w'))
    stack.enter_context(redirect_stdout(log)) # fix: never exit context

    # Set session for Keras
    sess = stack.enter_context(tf.Session())
    K.set_session(sess)

    # Get dataset type, models and model training info, CNN
    dataset = data.restore_store(args.store_base) # initially for shape
    modelstore = model.getmodelstore(args.store_base, dataset.name)
    cnn_logit = modelstore.getblankmodel(save=False)
    plot_model(cnn_logit, to_file='model_plot_cnn.png', show_shapes=True)

    # Create prediction store, and if needed, get attack store.
    if args.use_attacks:
      attackstore = attack.get_store(args.store_base_attack)
      predstore = prediction.get_store(args.store_base_attack)
    else:
      attackstore = None
      predstore = prediction.get_store(args.store_base)

    # TODO
    # Fake 1
    #preds_fake = GridPredLayer(cnn_logit, modelstore.obscure)(place_image)
    # Fake 2
    #preds_model = make_predgrid_model(cnn_logit, 7, 1, 10)
    #lay_preds = preds_model([place_image, lay_sparse])
    #_d_print(lay_preds, 'lay_preds')


    # Model: Softmax prediction
    # Image -> Sparse -> cnn_logit -> softmax

    # Input placeholders
    place_image = Input(shape=dataset.shape, name='image')

    # Create desired corners and sparsity masks
    lay_true = TrueLayer()(place_image)
    range_size = dataset.shape[0] - modelstore.obscure + 1
    corner_ref = CornerLayer(sess, range_size)
    lay_corner = corner_ref(lay_true)
    sparse_ref = SparseLayer(sess, dataset.shape, modelstore.obscure)
    lay_sparse = sparse_ref(lay_corner)
    _d_print(lay_sparse, 'lay_sparse')

    # Sparse image based on sparsity mask
    sparse_image = Multiply(name='sparse_image')([place_image, lay_sparse])
    _d_print(sparse_image, 'sparse_image')

    # CNN model
    lay_logit = cnn_logit([sparse_image, lay_sparse])

    # Program model
    model_soft = Model(inputs=place_image,
                       outputs=Activation('softmax', name='softmax')(lay_logit))

    # Init tensorflow variables, plot architechure
    #init = tf.variables_initializer(var_list=[obscure_layer.mask])
    #sess.run(init)
    plot_model(model_soft, to_file='model_plot_obscure.png', show_shapes=True)

    # Do each experiment
    for rep in [0] if args.use_attacks else range(modelstore.repeats):
      do_one_experiment(rep)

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
  run(args)
  print('Done gridpredict.') # should go to console, regardless of logging.

if __name__ == '__main__':
  parse_args()
