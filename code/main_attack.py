## main_attack.py -- Attack mnist CNN, using args
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Train and validate MNIST CNN.

"""

import argparse
from time import localtime, strftime
from collections import defaultdict
from contextlib import ExitStack, redirect_stdout
import os

import keras
from keras import backend as K
from keras.layers import Input, Activation
from keras.models import Model
import numpy as np
import tensorflow as tf

from data import IM_SZ, IM_C, INPUT_SHAPE, PARTS, NUM_LABELS
import data.mnist
from data.generator import GenFactory
from cnn import OurCNN
from layer_report import LayerClassRate
from layer_report import find_rates, print_rates, print_rates_head

from ncrobust.l0_attack import CarliniL0
from ncrobust.l2_attack import CarliniL2

CNN_NAME = 'LeNet'  # CNN BN is not suited for small training sets.

OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore
VERBOSE_TRAIN = 2   # 0= nothing,  1: 2 + batches progress,  2: time, results
VERBOSE_EVAL = 2

BASE_METRICS = True  # Bug if do both at once, so just do one till fix

def confidence(_y_true, y_pred):
  """Return confidence of top output label."""
  return tf.reduce_mean(tf.reduce_max(y_pred, axis=1), name='confidence')

def main(args) -> None:
  """Test."""
  # pylint: disable=too-many-locals,too-many-branches

  now = strftime("%Y_%m_%d_%a_%H%M%S_%Z", localtime())
  print(now)

  with ExitStack() as stack:
    if args.log:
      os.makedirs('../results', exist_ok=True)
      log = stack.enter_context(open('../results/' + now + '.txt', 'w'))
      stack.enter_context(redirect_stdout(log))
    sess = stack.enter_context(tf.Session())
    K.set_session(sess)

    # Get data and generator
    (x_train, y_train), (_x_test, _y_test) = data.mnist.load_data(args.trim)
    gen = GenFactory(x_train, y_train)
    # Should release data pointers

    # Create empty results list {part: {metric: [trial_1, trial_2, ...]}}
    trials_list = defaultdict(lambda: defaultdict(list))

    for _rep in range(args.repeats):
      gen.randomize()

      # Make predict cnn
      cnn_logit = OurCNN(IM_SZ, IM_C, NUM_LABELS, cnn_name=CNN_NAME)

      # use our own AreaDropout layer as start of model_soft
      # Image -> AreaDrop -> model_logit-> softmax

      # Make train model, wrapping cnn_logit in a softmax
      model_soft = Model(inputs=cnn_logit.inputs,
                         outputs=Activation('softmax')(cnn_logit.outputs[0]))
      model_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
                         optimizer=OPTIMIZER, metrics=['accuracy', confidence])

      # Train
      model_soft.fit_generator(
        gen.train(), gen.train_batches,
        validation_data=gen.valid(), validation_steps=gen.valid_batches,
        epochs=args.epochs, verbose=VERBOSE_TRAIN,)


      # Evaluate
      if BASE_METRICS:
        for part, my_gen, batches in [
            ('train', gen.train(as_tuple=False), gen.train_batches,),
            ('valid', gen.valid(as_tuple=False), gen.valid_batches,),
        ]:
          eval_res = model_soft.evaluate_generator(my_gen, batches)
          for met, val in zip(model_soft.metrics_names, eval_res):
            trials_list[part][met].append(val)

      else:  # Predict some extra metrics (more for use later)
        # Model to create extra metrics from input images
        img = Input(shape=INPUT_SHAPE, name='img')
        gold_int = Input(shape=(1,), dtype=tf.int64, name='gold_int')
        lay_logit = cnn_logit(img)
        lay_are_x = LayerClassRate()([gold_int, lay_logit])
        model_rates = Model(inputs=[img, gold_int],
                            outputs=lay_are_x)

        # Score for each partition
        for part, my_gen, batches in [
            ('train', gen.train(as_tuple=False), gen.train_batches,),
            ('valid', gen.valid(as_tuple=False), gen.valid_batches,),
        ]:
          # Our classification rates on input images
          #print('\n{}'.format(part))
          are_x = model_rates.predict_generator(my_gen, batches,
                                                verbose=VERBOSE_EVAL)
          rates = find_rates(are_x)
          for key, vals in rates.items():
            trials_list[part][key].append(vals)

    # Report accuracy
    if BASE_METRICS:
      print(' '.join(model_soft.metrics_names), 'standard deviations')
      for part, dic in [(p, trials_list[p]) for p in PARTS]:
        for met, vals in dic.items():
          trials_list[part][met] = (np.mean(vals), np.std(vals))
        print_rates(part, trials_list[part], model_soft.metrics_names)

    else: # Report extra metrics stats
      print_rates_head(trials_list['train'])
      for part, dic in [(p, trials_list[p]) for p in PARTS]:
        for met, vals in dic.items():
          trials_list[part][met] = (np.mean(vals), np.std(vals))
        print_rates(part, trials_list[part])

    print('Epochs: {0.epochs}  Repeats: {0.repeats}.'.format(args))

    #####
    # Attack
    if True:
      K.set_learning_phase(0)
      a_data = x_train[0:9]
      a_cnn = cnn_logit
      a_tgt = [0, 1, 2, 3, 4, 5, 6, 7, 8] # just 'random' targets

      attack = CarliniL0(sess, a_cnn, max_iterations=100)
      #attack = CarliniL2(sess, a_cnn, # L2 attack only
      #                  batch_size=9, confidence=0,
      #                  max_iterations=1000)

      #valid = None
      #valid = np.ones((1, IM_SZ, IM_SZ, IM_C))
      valid = np.zeros((1, IM_SZ, IM_SZ, IM_C))
      #valid[0, 4:24, 4:24, 0] = 1  # works
      #valid[0, 8:21, 8:21, 0] = 1  # works, x4
      valid[0, 9:20, 9:20, 0] = 1  # fails twice
      #valid[0, 10:19, 10:19, 0] = 1  # fails twice

      inputs, targets = (a_data,
                         np.eye(a_cnn.num_labels)[a_tgt]) # create one-hots
      _adv = attack.attack(inputs, targets, valid)

      print('attacks shape', _adv.shape)
      assert _adv.size == a_data.size, (_adv.size, a_data.size)

      # Print L2's of attacks
      for adv, orig in zip(a_data, _adv):
        diff = orig-adv
        L0 = np.sum(np.all(np.abs(diff)<.0001,axis=2))  # v.s. np.count_nonzero(diff)
        print("L0 {} L2? {}".format(L0, np.linalg.norm(diff, None)))

    print('Done\n')

def parse_args() -> None:
  """Parse arguments. Interface from command line to argument passing."""
  parser = argparse.ArgumentParser(add_help=True, description=__doc__)
  parser.add_argument(
    '-epochs', metavar='epochs', dest='epochs', type=int,
    default=10,  # 10 works, 20 good, 30-40 max for MNIST
    help="Number of training steps.",
  )
  parser.add_argument(
    '-repeats', metavar='repeats', dest='repeats', type=int,
    default=3,  # 3 at min, 5 is good, 10 is sufficient
    help="Number of repetitions of experiments to find median.",
  )
  parser.add_argument(
    '-trim', metavar='trim', dest='trim', type=int,
    default=None,  # 1000 fast, 6000 decent,  None full data
    help="When to stop reading data for train/val sets.",
  )
  parser.add_argument(
    '-log', metavar='log', dest='log', type=bool,
    default=False,
    help="Whether prints should go to log file.",
  )
  args = parser.parse_args()

  main(args)
  print('Done.')

if __name__ == '__main__':
  parse_args()
