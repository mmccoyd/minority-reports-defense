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

import keras
from keras.layers import Input, Activation
from keras.layers import GaussianNoise
from keras.models import Model
import numpy as np
import tensorflow as tf

from data import IM_SZ, IM_C, INPUT_SHAPE, PARTS, NUM_LABELS # 28, 1, (28,28,1), ['train','valid'], 10
import data.mnist
from data.generator import MyGen
from cnn import OurCNN
from layer_report import LayerClassRate
from layer_report import find_rates, print_rates, print_rates_head
from center_paste_layer import CenterPasteLayer

CNN_NAME = 'LeNet'  # CNN BN is not suited for small training sets.
OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore
VERBOSE_TRAIN = 2   # 0: nothing,  1: 2 + batches progress,  2: time, results
VERBOSE_EVAL = 2

def confidence(_y_true, y_pred):
  """Return confidence of top output label."""
  return tf.reduce_mean(tf.reduce_max(y_pred, axis=1), name='confidence')

def main(args):
  """Test."""
  # pylint: disable=too-many-locals,too-many-branches
  now = strftime("%Y_%m_%d_%a_%H%M%S_%Z", localtime())
  print(now)

  with ExitStack() as stack:
    if args.log:
      log = stack.enter_context(open('../results/' + now + '.txt', 'w'))
      stack.enter_context(redirect_stdout(log))

    # Get data and generator
    (x_train, y_train), (_x_test, _y_test) = data.mnist.load_data(args.trim)
    gen = MyGen(x_train, y_train)

    # Create empty results list {part: {metric: [trial_1, trial_2, ...]}}
    trials_list = defaultdict(lambda: defaultdict(list))
    trials_list_attack = defaultdict(lambda: defaultdict(list))

    for _rep in range(args.repeats):
      gen.randomize()

      # Make predict cnn
      cnn_logit = OurCNN(IM_SZ, IM_C, NUM_LABELS, cnn_name=CNN_NAME)

      # use our own AreaDropout layer as start of model_soft
      # Image -> AreaDrop -> model_logit-> softmax

      # Make train cnn, wrapping cnn_logit in a softmax
      # Image -> model_logit-> softmax
      place_img = Input(shape=INPUT_SHAPE, name='img')
      lay_logit = cnn_logit(place_img)
      model_soft = Model(inputs=place_img,
                         outputs=Activation('softmax')(lay_logit))
      model_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
                         optimizer=OPTIMIZER, metrics=['accuracy', confidence])

      # Train
      model_soft.fit_generator(
        gen.train(), gen.train_batches,
        validation_data=gen.valid(), validation_steps=gen.valid_batches,
        epochs=args.epochs, verbose=VERBOSE_TRAIN,)

      # Evaluate
      for part, my_gen, batches in [
          ('train', gen.train(as_tuple=False), gen.train_batches,),
          ('valid', gen.valid(as_tuple=False), gen.valid_batches,),
      ]:
        eval_res = model_soft.evaluate_generator(my_gen, batches)
        for met, val in zip(model_soft.metrics_names, eval_res):
          trials_list[part][met].append(val)

      # Attack: add a pre-processing CenterPasteLayer between input and trained model.
      # Image -> CenterPasteLayer -> model_logit-> softmax
      cp_layer = CenterPasteLayer(x_train, y_train, target_label=args.target_label, center_size=args.area_size)
      cp_layer = cp_layer(place_img)
      cp_layer = cnn_logit(cp_layer)
      model_cp_soft = Model(inputs=place_img, outputs=Activation('softmax')(cp_layer))
      model_cp_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
                             optimizer=OPTIMIZER, metrics=['accuracy', confidence])

      # print(model_cp_soft.summary())

      # Evaluate attack.
      for part, my_gen, batches in [
          ('train', gen.train(as_tuple=False), gen.train_batches,),
          ('valid', gen.valid(as_tuple=False), gen.valid_batches,),
      ]:
        eval_res = model_cp_soft.evaluate_generator(my_gen, batches)
        for met, val in zip(model_cp_soft.metrics_names, eval_res):
          trials_list_attack[part][met].append(val)


    # Report normal accuracy
    print('=== normal report ===')
    print(' '.join(model_soft.metrics_names), 'standard deviations')
    for part, dic in [(p, trials_list[p]) for p in PARTS]:
      for met, vals in dic.items():
        trials_list[part][met] = (np.mean(vals), np.std(vals))
      print_rates(part, trials_list[part], model_soft.metrics_names)

    # Report under attack accuracy
    print('=== under center paste attack report ===')
    print(' '.join(model_cp_soft.metrics_names), 'standard deviations')
    for part, dic in [(p, trials_list_attack[p]) for p in PARTS]:
      for met, vals in dic.items():
        trials_list_attack[part][met] = (np.mean(vals), np.std(vals))
      print_rates(part, trials_list_attack[part], model_cp_soft.metrics_names)



    print('Epochs: {0.epochs}  Repeats: {0.repeats}.'.format(args))
    print('Done\n')

def parse_args():
  """Parse arguments."""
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
  parser.add_argument(
    '-area_size', metavar='area_size', dest='area_size', type=int,
    default=4, 
    help="Size of the center attacking area.",
  )
  parser.add_argument(
    '-target_label', metavar='target_label', dest='target_label', type=int,
    default=5, 
    help="The label used to select target image carrying out center paste attack.",
  )
  args = parser.parse_args()

  main(args)
  print('Done.')

if __name__ == '__main__':
  parse_args()
