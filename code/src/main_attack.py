## main_attack.py -- Create attack images on mnist CNN
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Load and attack saved CNN using modified Carline L0 attack.
Attack is limited to small area.

Input:
  Model(s) in ../results/models/models

Usage:
  src$ python3 main_attack.py

"""

import argparse
import configparser
from collections import defaultdict
from contextlib import ExitStack, redirect_stdout
import datetime
import os

import keras
from keras import backend as K
from keras.layers import Input, Activation
from keras.models import Model
import numpy as np
import tensorflow as tf
from typing import Tuple

from cnn import OurCNN
from config import TIME_FORMAT
from config import DEFAULT_MODELS
from config import CNN_CONF_FILE, TRAIN_CONF_FILE, MODELS_REPS_DIR
from config import DATA_PERMUTE_FILE, MODEL_ALL_PIXELS
from config import DEFAULT_ATTACKBASE, DEFAULT_ATTACKS_ORIG_DIR
from config import ATTACK_FMT, ATTACK_RE, ORIG_FMT
from data import PARTS
import data.mnist
import data.util
from data.generator import GenFactory

from data.util import img_to_str
from layer_report import print_rates

from ncrobust.l0_attack import CarliniL0

# Command line argument defaults
REP_PERMUTE_FILE = os.path.join(MODELS_REPS_DIR, DATA_PERMUTE_FILE)
REP_MODEL_WEIGHTS = os.path.join(MODELS_REPS_DIR, MODEL_ALL_PIXELS)

DEFAULT_SAVEBASE = os.path.join(DEFAULT_ATTACKBASE, "attacks_{0.now}")

NUM_IMAGES = 200
OBSCURE_SIZE = 6
COL_RANGE = range(12, 18)
ROW_RANGE = range(7, 12)
# Attack parameters
CONFIDENCE = 5   # 5->98% conf  9-> 99.95%
INITIAL_CONST = 1e-3
LARGEST_CONST = 2e30
MAX_ITERS = 20


OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore

def parse_file_name(name: str) -> Tuple[int, int, int, int, int]:
  """From attack file name return: (id, true, row, col, size, target)"""
  match = ATTACK_RE.match(name)
  if not match:
    raise ValueError("File name not expected pattern", name)
  return match.groups()

def softmax_from_logit(logit): # -> [[.. .. ..]]
  """Compute softmax for scores in logit.
  logits can be one set [., ., ...] or several [[., ., ., ...]]
  return has same shape as input
  """
  e_logit = np.exp(logit - logit.max(axis=-1, keepdims=True))
  return e_logit / e_logit.sum(axis=-1, keepdims=True)

def confidence(_y_true, y_pred):
  """Return confidence of top output label."""
  return tf.reduce_mean(tf.reduce_max(y_pred, axis=1), name='confidence')

def main(args) -> None:
  """Attack CNN loaded from file."""
  # pylint: disable=too-many-locals,too-many-branches

  def get_valid(row, col, _size) -> np.ndarray:
    """Create a valid array of needed size.
    Old results
    #valid[0, 10:20, 10:20, 0] = 1  # 5 of 6 works w/ confidence 9 ->99.95% conf
    #valid[0, 10:19, 10:19, 0] = 1  # 9x9 works 5 of 6 w/ conf 5
    #valid[0, 10:18, 10:18, 0] = 1  # 8x8  works  5 of 6 w/ conf 5
    #valid[0, 10:17, 10:17, 0] = 1  # 7x7  w/ conf .5
    #valid[0, 10:16, 10:16, 0] = 1  #  6x6  fails 6 of 6 w/ conf .5
    """
    valid = np.zeros((1, im_sz, im_sz, im_c))
    valid[0, row:row+OBSCURE_SIZE, col:col+OBSCURE_SIZE, 0] = 1

    # Print array of valid change pixels as reference
    print("valid array\n", img_to_str(valid-0.5))
    return valid

  def attack() -> None:
    """Iterate over positions trying to find attacks for base images."""
    print('attack')

    # Get some images and correct labels
    images = gen_fact.records.image[:NUM_IMAGES]
    labels = gen_fact.records.label[:NUM_IMAGES]
    ids = gen_fact.records.id[:NUM_IMAGES]

    # Pick target labels different from correct
    targets = (labels + 1) % cnn_logit.num_labels
    targets_hot = np.eye(cnn_logit.num_labels)[targets]

    # Prep model
    K.set_learning_phase(0)

    # Create attack
    attack = CarliniL0(sess, cnn_logit,
                       max_iterations=MAX_ITERS,
                       #abort_early=False,
                       initial_const=INITIAL_CONST,
                       largest_const=LARGEST_CONST,
                       confidence=CONFIDENCE,
                      )

    for row in ROW_RANGE:
      for col in COL_RANGE:
        print('row {} col {}'.format(row, col), flush=True)
        valid = get_valid(row, col, OBSCURE_SIZE)

        # Attack
        stickers, logits = attack.attack(images, targets_hot, valid)

        # Basic info about result
        print('Return type ', type(stickers))
        print('Attacks shape', stickers.shape)
        print('Logits shape', logits.shape)
        #assert stickers.size == a_data.size, (stickers.size, a_data.size)

        attack_softmax = softmax_from_logit(logits)

        # Check for success
        print('attack images')
        still_need_attack = np.ones(images.shape[0], dtype=bool)
        for i, (orig, o_lab, t_lab, sticker, soft, id_) in enumerate(zip(
            images, labels, targets, stickers, attack_softmax, ids)):
          #att_img, att_score = attack   BUG restore

          print(('\nImage {} '
                 'true: {} target {} classified as {} '
                 'confidence {:6.4f}').format(
                   i,
                   o_lab, t_lab, np.argmax(soft),
                   np.max(soft)))

          # If any pixel is non-zero, print attack image
          if sticker.any():
            print('Attack image\n{}'.format(img_to_str(orig, sticker)))

            # Save attack image
            data.util.save_png(sticker, os.path.join(
              savedir,
              ATTACK_FMT.format(
                id=id_, true=o_lab,
                col=col, row=row, size=OBSCURE_SIZE, target=t_lab)))

            # Save base image
            data.util.save_png(orig, os.path.join(
              savedir, DEFAULT_ATTACKS_ORIG_DIR,
              ORIG_FMT.format(id=id_, true=o_lab)))

            # Mark as not need attack
            still_need_attack[i] = False

            # Print L0, L2
            diff = sticker - orig
            L0 = np.sum( #pylint: disable=invalid-name
              np.all(np.abs(diff) > 0.0001, axis=2))
            # v.s. np.count_nonzero(diff)
            print("L0 {} L2? {}".format(L0, np.linalg.norm(diff, None)))

        # Trim from images those already found attack images for TODO structured
        images = images[still_need_attack]
        labels = labels[still_need_attack]
        ids = ids[still_need_attack]
        targets = targets[still_need_attack]
        targets_hot = targets_hot[still_need_attack]


  def _evaluation() -> None:
    # Create empty results list {part: {metric: [trial_1, trial_2, ...]}}
    trials_list = defaultdict(lambda: defaultdict(list))

    # Evaluate (Train and Validation)
    for (part, my_gen, batches) in [
        ('train', gen_fact.train(as_tuple=False), gen_fact.train_batches),
        ('valid', gen_fact.valid(as_tuple=False), gen_fact.valid_batches)]:
      metrics = model_soft.evaluate_generator(my_gen, batches)
      assert model_soft.metrics_names[1] == 'acc'
      trials_list[part]['acc'].append(metrics[1])

    # Report accuracy
    print(' '.join(model_soft.metrics_names), 'standard deviations')
    for part, dic in [(p, trials_list[p]) for p in PARTS]:
      for met, vals in dic.items():
        trials_list[part][met] = (np.mean(vals), np.std(vals))
    print_rates(part, trials_list[part], model_soft.metrics_names)

    #predicts = model_soft.predict_generator(
    #  gen_fact.valid(as_tuple=True), gen_fact.valid_batches)
    #    print('Original predicts', predicts)

  def one_experiment(rep):
    """Use one experiment's model."""
    print('Repeat', rep)

    # Load data permutation
    with open(os.path.join(
      args.models, REP_PERMUTE_FILE.format(rep=rep)), 'r') as perm_file:
      gen_fact.load_ratio_perm(perm_file)

    # Load weights
    cnn_logit.load_weights(os.path.join(
      args.models, args.modelweights.format(rep=rep)))

    #evaluation()
    attack()

  with ExitStack() as stack:
    # Get timestamp, and print
    args.now = datetime.datetime.now().strftime(TIME_FORMAT)
    print(args.now)

    # Get needed file objects
    cnn_file = open(os.path.join(args.models, args.cnnconfig), 'r')
    train_file = open(os.path.join(args.models, args.trainconfig), 'r')

    # Load config data used in training
    train_cfg = configparser.ConfigParser()
    with train_file as in_file:
      train_cfg.read_file(in_file)
    trim = train_cfg['Data'].getint('trim')

    # Create results dir
    savedir = DEFAULT_SAVEBASE.format(args)
    os.makedirs(savedir)
    os.makedirs(os.path.join(savedir, DEFAULT_ATTACKS_ORIG_DIR))

    # Start log
    log = stack.enter_context(open(os.path.join(savedir, 'log.txt'), 'w'))
    stack.enter_context(redirect_stdout(log))

    # Log attack parameters
    print('Attack: num images {}, col range {}, row range {}'.format(
      NUM_IMAGES, COL_RANGE, ROW_RANGE))
    print('obscure', OBSCURE_SIZE)

    # Set session for Keras
    sess = stack.enter_context(tf.Session())
    K.set_session(sess)

    # Create CNN from config
    cnn_logit = OurCNN.fromconfigfile(cnn_file)

    # Get data and generator factory
    (x_train, y_train), (_, _) = data.mnist.load_data(trim)
    gen_fact = GenFactory(x_train, y_train)
    im_sz = gen_fact.shape[0]
    im_c =  gen_fact.shape[2]

    # Model: Softmax prediction
    # Image -> cnn_logit -> softmax
    place_img = Input(shape=cnn_logit.inputshape, name='img')
    lay_logit = cnn_logit(place_img)
    model_soft = Model(inputs=place_img,
                       outputs=Activation('softmax')(lay_logit))
    model_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
                       optimizer=OPTIMIZER, metrics=['accuracy', confidence])

    # Attack each experiment's main model
    for rep in [0]: #range(train_cfg['Train'].getint('repeats')):
      one_experiment(rep)

    print('Done\n')

def parse_args() -> None:
  """Parse arguments. Interface from command line to argument passing."""
  parser = argparse.ArgumentParser(
    add_help=True, description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument(
    '-models', default=DEFAULT_MODELS,
    help="Base directory with: config and models (default: %(default)s)",
  )
  parser.add_argument(
    '-cnnconfig', default=CNN_CONF_FILE,
    help="Model config file under -models (default: %(default)s)",
  )
  parser.add_argument(
    '-trainconfig', default=TRAIN_CONF_FILE,
    help="Train config file under -models (default: %(default)s)",
  )
  parser.add_argument(
    '-modelweights', default=REP_MODEL_WEIGHTS,
    help="Model weights file, under -models (default: %(default)s)",
  )

  args = parser.parse_args()
  main(args)
  print('Done, attack.')

if __name__ == '__main__':
  parse_args()
