## Copyright (C) 2017, Xinyu Liu <xinyuliu@berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.
"""
Train and validate MNIST CNN.
"""
import argparse
# import pickle
from time import localtime, strftime
from collections import defaultdict
from contextlib import ExitStack, redirect_stdout

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import keras
from keras.layers import Input, Activation
from keras.models import Model
import data.mnist
from data import IM_SZ, IM_C, INPUT_SHAPE, PARTS, NUM_LABELS #28,1,(28,28,1),['train','valid'],10
from data.generator import GenFactory
from cnn import OurCNN
from center_paste_layer import CenterPasteLayer

CNN_NAME = 'LeNet'  # CNN BN is not suited for small training sets.
OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore
VERBOSE_TRAIN = 0   # 0: nothing,  1: 2 + batches progress,  2: time, results
VERBOSE_EVAL = 0
LABEL_SHAPE = (1,)
CENTER_SIZE = np.arange(4, 26, 2)


def confidence(_y_true, y_pred):
  """Return confidence of top output label. """
  return tf.reduce_mean(tf.reduce_max(y_pred, axis=1), name='confidence')

def target_attack_success_rate(y_target, y_pred):
  """Compute success rate of target attack. y_true == y_target. """
  return np.sum(y_pred == y_target)*1.0 / y_pred.shape[0]

def data_distribution(labels):
  """Find the distribution of a data matrix X associated with labels. """
  dist = defaultdict(int)
  for lab in labels:
    dist[lab] += 1
  print(sorted(dist.items()))

def plot_acc(attack_succ):
  """Plot 10x10 subplots to illustrate attack accuracy versus center paste size
     for each target label, true label pair. """
  fig, axes = plt.subplots(nrows=NUM_LABELS, ncols=NUM_LABELS,
                           figsize=(15, 15), sharex=True, sharey=True)
  # TODO: 1. split figure at columns True 4 and 5; 2. plot different attacks on the same figure.

  ##### set properties of figure and subplots. #####
  # set same axes for all subplots.
  plt.setp(axes, xticks=np.arange(4, 28, 4), yticks=[0, 0.5, 1])
  # set title for rows and columns.
  # https://stackoverflow.com/questions/25812255/row-and-column-headers-in-matplotlibs-subplots
  cols = ['True {}'.format(l) for l in range(NUM_LABELS)]
  rows = ['Target {}'.format(l) for l in range(NUM_LABELS)]
  for axis, col in zip(axes[0], cols):
    axis.set_title(col, fontsize=9)
  for axis, row in zip(axes[:, 0], rows):
    axis.set_ylabel(row, fontsize=9)
  # set a global title.
  fig.suptitle('Attack Success Rate vs Center Area Size for Target and True Labels',
               fontsize=12)

  ##### plot 10x10 subplots with empty plots at the diagonal. #####
  for target_label in range(NUM_LABELS):
    for true_label in range(NUM_LABELS):
      subplot = axes[target_label, true_label]
      if target_label != true_label:
        dic = attack_succ[target_label][true_label]
        sizes = list(dic.keys())
        accs = list(dic.values())
        subplot.plot(sizes, accs, 'ro')
  plt.show()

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
    gen = GenFactory(x_train, y_train)

    # Create empty results list {partition: {metric: [trial_1, trial_2, ...]}}
    trials_list = defaultdict(lambda: defaultdict(list))
    attack_succ = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    # {partition: {target_label: {true_label: {center_size: [...]}, ...}, ...}, ...}
    for _rep in range(args.repeats):
      gen.randomize()

      ######################################
      #######     Training Model    ########
      ######################################

      # Make predict cnn
      cnn_logit = OurCNN(IM_SZ, IM_C, NUM_LABELS, cnn_name=CNN_NAME)

      # Make train cnn, wrapping cnn_logit in a softmax
      # Image -> cnn_logit-> softmax -> y_pred
      #          \__ model_soft ___/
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
      for part, my_gen, batches in [
          ('train', gen.train(as_tuple=False), gen.train_batches,),
          ('valid', gen.valid(as_tuple=False), gen.valid_batches,),
      ]:
        eval_res = model_soft.evaluate_generator(my_gen, batches)
        for met, val in zip(model_soft.metrics_names, eval_res):
          trials_list[part][met].append(val)

      ######################################
      #######    Attacking Model    ########
      ######################################
      for target_label in range(NUM_LABELS):
        # randomly pick an image having target_label from training set as target_image.
        perm = np.random.permutation(y_train.size)
        x_perm = x_train[perm]
        y_perm = y_train[perm]
        target_image = x_perm[np.where(y_perm == target_label)][0]

        if args.debug:
          # visualize target_image
          pixels = target_image.reshape((IM_SZ, IM_SZ))
          plt.title('target_label: {}'.format(target_label))
          plt.imshow(pixels, cmap='gray')
          plt.show()

        for center_size in list(CENTER_SIZE):
          # print('Target label: {}. Center size: {}'.format(target_label, center_size))

          # Attack: add a pre-processing CenterPasteLayer between input and trained model.
          # Image -> |CenterPasteLayer -> cnn_logit -> softmax| -> y_pred
          # Label -> |              ------->                  | -> y_true
          #           \___________ cp_model_soft _____________/
          place_img = Input(shape=INPUT_SHAPE, name='img')
          place_label = Input(shape=LABEL_SHAPE, dtype=tf.int64, name='true_label')
          cp_layer_obj = CenterPasteLayer(target_image, center_size, name='center_paste')
          cp_layer = cp_layer_obj(place_img)
          cp_layer = cnn_logit(cp_layer)
          cp_model_soft = Model(inputs=[place_img, place_label],
                                outputs=[Activation('softmax')(cp_layer), place_label])

          # Evaluate accuracy of targeted attack.
          # Success rate of images being classified as targeted labels.
          for part, my_gen, batches in [
              ('train', gen.train(as_tuple=False), gen.train_batches,),
              ('valid', gen.valid(as_tuple=False), gen.valid_batches,),
          ]:
            y_pred_prob, y_true = cp_model_soft.predict_generator(my_gen, batches,
                                                                  verbose=VERBOSE_EVAL)
            # TODO: why? ndarray and list
            # print('y_pred type {}, y_true type {}'.format(type(y_pred_prob), type(y_true)))
            if isinstance(y_pred_prob, list):
              y_pred_prob = y_pred_prob[0]
            if isinstance(y_true, list):
              y_true = y_true[0]

            y_pred = np.argmax(y_pred_prob, axis=1) # convert one-hot vectors to classifications.
            y_true = np.reshape(y_true, y_pred.shape[0])
            if args.debug and part == 'valid':
              data_distribution(y_pred)
              data_distribution(y_true)

            for true_label in range(NUM_LABELS):
              attack_success = target_attack_success_rate(target_label,
                                                          y_pred[y_true == true_label])
              attack_succ[part][target_label][true_label][center_size].append(attack_success)


    # compute average accuracy after *repeats* repetitions.
    # TODO: clean this up.
    for part, dic_part in [(p, attack_succ[p]) for p in PARTS]:
      for target, dic_target in [(target, dic_part[target]) for target in range(NUM_LABELS)]:
        for true, dic_true in [(true, dic_target[true]) for true in range(NUM_LABELS)]:
          for center_sz, accs in dic_true.items():
            attack_succ[part][target][true][center_sz] = np.mean(accs) #[np.mean(accs),np.std(accs)]
            if part == 'valid':
              print('Target: {}; True: {}; Size: {}; Attack success rate mean: {}, std: {}'.
                    format(target, true, center_sz, np.mean(accs), np.std(accs)))
    # print(attack_succ['valid'])

    plot_acc(attack_succ['valid'])
    # with open('attack_succ.pkl', 'wb') as f:
    #   pickle.dump(attack_succ['valid'], f)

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
    default=1000,  # 1000 fast, 6000 decent,  None full data
    help="When to stop reading data for train/val sets.",
  )
  parser.add_argument(
    '-log', metavar='log', dest='log', type=bool,
    default=False,
    help="Whether prints should go to log file.",
  )
  # parser.add_argument(
  #   '-center_size', metavar='center_size', dest='center_size', type=int,
  #   default=4,
  #   help="Size of the center attacking area.",
  # )
  # parser.add_argument(
  #   '-target_label', metavar='target_label', dest='target_label', type=int,
  #   default=5,
  #   help="The label used to select target image carrying out center paste attack.",
  # )
  parser.add_argument(
    '-debug', metavar='debug', dest='debug', type=bool,
    default=False,
    help="turn on/off debug print or plot.",
  )
  args = parser.parse_args()

  main(args)
  print('main done.')

if __name__ == '__main__':
  parse_args()

# TODO:
# 1. plots of percentage of images w/ best confidence (already have), confidence over 80%, 90%.
# on the same 90-plot add 80%, 90%.
# 90-plot: success rate vs. size for multiple confidence thresholds.
# 2. "pickle" attack_succ dict to temp file.
# 3. re-use model weights at each repeat.
