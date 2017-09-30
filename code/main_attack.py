## main_attack.py -- Attack saved mnist CNN
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Load and attack saved CNN using modified Carline L0 attack.
Attack is limited to small area.

Input:
  Model(s) in ../results/models/models

"""

import argparse
import configparser
from time import localtime, strftime
from collections import defaultdict
from contextlib import ExitStack, redirect_stdout
import datetime
import os

import keras
from keras import backend as K
from keras.layers import Input, Activation, Lambda
from keras.models import Model
import numpy as np
import tensorflow as tf

from cnn import OurCNN
from data import IM_SZ, IM_C, INPUT_SHAPE, PARTS, NUM_LABELS
import data.mnist
import data.util
from data.generator import GenFactory

from data.util import img_to_str
#from layer_report import LayerClassRate
from layer_report import find_rates, print_rates, print_rates_head

from ncrobust.l0_attack import CarliniL0

# Command line argument defaults
DEFAULT_MODELBASE = '../results/models/models'
DEFAULT_MODELCONFIG = 'cnn.conf'
DEFAULT_TRAINCONFIG = 'train.conf'
DEFAULT_MODELWEIGHTS = 'models0/model_all_pixels'

LOG_DIR = '../results/attacks/'
OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore
VERBOSE_EVAL = 2
TIME_FORMAT = "%Y%m%d_%H%M%S"  # YYYYMMDD_HHMMSS


def softmax(x): # -> [[.. .. ..]]
    """Compute softmax for scores in x."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()

def confidence(_y_true, y_pred):
  """Return confidence of top output label."""
  return tf.reduce_mean(tf.reduce_max(y_pred, axis=1), name='confidence')

def main(args) -> None:
  """Attack CNN loaded from file."""
  # pylint: disable=too-many-locals,too-many-branches

  # Get timestamp, and print
  args.now = datetime.datetime.now().strftime(TIME_FORMAT)
  print(args.now)

  with ExitStack() as stack:
    # Get needed file objects
    cnn_file = open(os.path.join(args.modelbase, args.modelconfig), 'r')
    train_file = open(os.path.join(args.modelbase, args.trainconfig), 'r')
    weights_file = open(os.path.join(args.modelbase, args.modelweights ), 'r')

    # Load config data used in training
    train_cfg = configparser.ConfigParser()
    with train_file as in_file:
      train_cfg.read_file(in_file)
    trim = train_cfg['Data'].getint('trim')

    # Start log
    os.makedirs(LOG_DIR, exist_ok=True)
    log = stack.enter_context(
      open(os.path.join(LOG_DIR, args.now) + '.txt', 'w'))
    stack.enter_context(redirect_stdout(log))

    # Set session for Keras
    sess = stack.enter_context(tf.Session())
    K.set_session(sess)

    # Create CNN, loading config and then weights
    cnn_logit = OurCNN.fromconfigfile(cnn_file)
    cnn_logit.load_weights(os.path.join(args.modelbase, args.modelweights))

    # Get data and generator factory
    (x_train, y_train), (_, _) = data.mnist.load_data(trim)
    gen_fact = GenFactory(x_train, y_train)
    #x_train, y_train = None, None  # Release data pointers for space

    # TODO Load data permutation used to train

    # Log parameters of CNN use
    #print('Epochs: {0.epochs}, Repeats: {0.repeats}'.format(args))

    # Model: Softmax prediction
    # Image -> cnn_logit -> softmax
    place_img = Input(shape=cnn_logit.inputshape, name='img')
    lay_logit = cnn_logit(place_img)
    model_soft = Model(inputs=place_img,
                       outputs=Activation('softmax')(lay_logit))
    model_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
                       optimizer=OPTIMIZER, metrics=['accuracy', confidence])

    # Create empty results list {part: {metric: [trial_1, trial_2, ...]}}
    trials_list = defaultdict(lambda: defaultdict(list))

    #for _rep in range(args.repeats):
    #  print('repeat {}'.format(_rep))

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

    predicts = model_soft.predict_generator(
      gen_fact.valid(as_tuple=True), gen_fact.valid_batches)
    print('Attack predicts', predicts)

    #####
    # Attack
    if True:
      K.set_learning_phase(0)
      a_data = x_train[0:30]
      a_cnn = cnn_logit
      a_tgt = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] * 3 # just 'random' targets

      attack = CarliniL0(sess, a_cnn,
                         max_iterations=100,
                         abort_early=False,
      )

      # Set valid array of pixels for attack to change
      #valid = None
      #valid = np.ones((1, IM_SZ, IM_SZ, IM_C))
      valid = np.zeros((1, IM_SZ, IM_SZ, IM_C))
      valid[0, 4:24, 4:24, 0] = 1  # works
      #valid[0, 8:21, 8:21, 0] = 1  # works, x20
      #valid[0, 9:20, 9:20, 0] = 1  # fails twice
      #valid[0, 10:19, 10:19, 0] = 1  # fails twice
      #valid[0, 10:16, 10:16, 0] = 1  # fails twice  6x6

      # Print array of valid change pixels as reference
      print("valid array", img_to_str(valid-0.5))

      inputs, targets = (a_data,
                         np.eye(a_cnn.num_labels)[a_tgt]) # create one-hots
      _adv = attack.attack(inputs, targets) # BUG re add valid, valid)

      #print('attacks shape', _adv.shape)
      #assert _adv.size == a_data.size, (_adv.size, a_data.size)

      print('attack images')
      for i, (orig, attack) in enumerate(zip(a_data, _adv)):
        #att_img, att_score = attack   BUG restore
        att_img = attack
        print(att_img.shape) #, att_score.shape)  BUG
        if att_img.any():
          print('Attack image\n{}'.format(img_to_str(orig, att_img)))
        if False: # BUG   att_score.any():

          # Print predicted label and full softmax
          soft = softmax(att_score)[0]
          pred = np.argmax(soft)
          print('predicted: {}, attack scores '.format(pred), end='')
          for s in soft:
            print('{:4.2f} '.format(s), end='')
          print()
          # Save attack image
          data.util.save_png(att_img, 'attack{}_as{}'.format(i, pred))
          # Print L0, L2
          diff = att_img - orig
          L0 = np.sum(np.all(np.abs(diff)>0.0001,axis=2))
          # v.s. np.count_nonzero(diff)
          print("L0 {} L2? {}".format(L0, np.linalg.norm(diff, None)))

      # Send attack to model
      #attack_predicts = model_int.predict_on_batch([_adv, K.learning_phase()])
      #predicts = model_int.predict_generator(
      #   gen_fact.valid(as_tuple=True), gen_fact.valid_batches)
      #print('Attack predicts', attack_predicts)

    print('Done\n')

def parse_args() -> None:
  """Parse arguments. Interface from command line to argument passing."""
  parser = argparse.ArgumentParser(
    add_help=True, description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument(
    '-modelbase', default=DEFAULT_MODELBASE,
    help="Base directory with: config and models"
    " (default: %(default)s)",
  )
  parser.add_argument(
    '-modelconfig', default=DEFAULT_MODELCONFIG,
    help="Model config file (default: %(default)s)",
  )
  parser.add_argument(
    '-trainconfig', default=DEFAULT_TRAINCONFIG,
    help="Train config file (default: %(default)s)",
  )
  parser.add_argument(
    '-modelweights', default=DEFAULT_MODELWEIGHTS,
    help="Model weights file (default: %(default)s)",
  )

  args = parser.parse_args()

  main(args)
  print('Done.')

if __name__ == '__main__':
  parse_args()
