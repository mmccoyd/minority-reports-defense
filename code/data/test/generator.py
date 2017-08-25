## generator.py -- Test the generator code
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.


"""
We really want to test that we do not mess up the image label correspondence.
So we train a model, then exercise the generator methods again, and see
 that the model still says we have the correspondence right.
"""

import numpy as np
import keras
from keras.layers import Input, Activation
from keras.models import Model

from data.generator import GenFactory
from data.mnist import load_data

from data.util import print_imgs_in_rows
from data import IM_SZ, IM_C, INPUT_SHAPE, NUM_LABELS

from model import OurModel

MODEL_NAME = 'LeNet'  # Model BN is not suited for small training sets.
OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore
EPOCHS = 2  # enough to do better that chance
VERBOSE = True   # Could do quiet, but still print tensorflow compile warnings.


def manual_looks_like_an_x_tests(gen):
  """Some things to check visually"""
  num_to_print = 5
  # Print some labels, test as each of the two types of returns
  # As two returns
  for name, flow in [
      ('train', gen.train()),
      ('valid', gen.valid()),
    ]:
    for imgs, labels in flow:
      print(name, end=' ')
      print(' '.join(['{:>2d}'.format(lab) for lab in labels[:num_to_print]]))
      print_imgs_in_rows(imgs[:num_to_print])
      break
  # As array return
  for name, flow in [
      ('train', gen.train(False)),
      ('valid', gen.valid(False)),
    ]:
    for im_lab in flow:
      imgs = im_lab[0]
      labels = im_lab[1]
      print(name, end=' ')
      print(' '.join(['{:>2d}'.format(lab) for lab in labels[:num_to_print]]))
      print_imgs_in_rows(imgs[:num_to_print])
      break

def max_is_correct(gen):
  """Assert max value is correct, and print for each batch"""
  for _name, flow, exp_max, batches in [
      ('train', gen.train(False), 10, gen.train_batches),
      ('valid', gen.valid(False), 10, gen.valid_batches),
    ]:
    bat = 0
    #print(name, end=' ')
    for im_lab in flow:
      labels = im_lab[1]
      max_lab = np.max(labels)
      #print(max_lab, end=' ')
      assert max_lab <= exp_max, (max_lab, exp_max)
      bat += 1
      if bat == batches:
        #print()
        break

def assert_labels(generator, model, _name, steps):
  """Assert that images and labels match."""
  loss_acc = model.evaluate_generator(generator, steps=steps)
  #print(_name, 'acc', loss_acc[1])
  assert loss_acc[1] > 0.90, loss_acc[1]


def main():
  """Test generator output, by use of quickly trained model."""
  # pylint: disable=too-many-locals

  # Get data, create generator
  (x_train, y_train), (_, _) = load_data()
  gen = GenFactory(x_train, y_train, 128)
  gen.randomize()

  #manual_looks_like_an_x_tests(gen)
  max_is_correct(gen)

  #return
  # Crude model to train
  model_logit = OurModel(IM_SZ, IM_C, NUM_LABELS, model_name=MODEL_NAME)

  # Make train model, wrapping model_logit in a softmax
  place_img = Input(shape=INPUT_SHAPE, name='img')
  lay_logit = model_logit(place_img)
  model_soft = Model(inputs=place_img,
                     outputs=Activation('softmax')(lay_logit))
  model_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
                     optimizer=OPTIMIZER, metrics=['accuracy'])

  # Train
  history = model_soft.fit_generator(# keras.callbacks.History
    gen.train(), gen.train_batches,
    #validation_data=gen.valid(), validation_steps=gen.valid_batches,
    epochs=EPOCHS, verbose=VERBOSE,)

  # assert trained accuracy is good
  #print('history', model_soft.metrics_names, history.history, '\n')
  assert history.history['acc'][-1] > 0.90, history.history

  # Randomize data
  gen.randomize()

  # Test image and labels still match up
  assert_labels(gen.train(), model_soft, 'train', gen.train_batches + 20)
  assert_labels(gen.valid(), model_soft, 'valid', gen.valid_batches + 20)

  # Randomize data again
  gen.randomize()

  # Test image and labels still match up
  assert_labels(gen.train(), model_soft, 'train', gen.train_batches + 20)
  assert_labels(gen.valid(), model_soft, 'valid', gen.valid_batches + 20)

  print('Asserts passed')

if __name__ == '__main__':
  main()
  print('done.')
