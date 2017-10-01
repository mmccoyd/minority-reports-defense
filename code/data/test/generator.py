## generator.py -- Test the generator code
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Test that image and label stay in sync by using recognizer after method calls.
"""

import numpy as np
import keras
from keras.layers import Input, Activation
from keras.models import Model

from data.generator import GenFactory
from data.mnist import load_data

from data.util import print_imgs_in_rows
from data import IM_SZ, IM_C, INPUT_SHAPE, NUM_LABELS

from cnn import OurCNN

CNN_NAME = 'LeNet'  # CNN 'BN' is not suited for small training sets.
OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore
EPOCHS = 2  # enough to do better that chance
VERBOSE = True   # Could do quiet, but still print tensorflow compile warnings.
TEMP_PERMUTE_FILE = 'temp_permute_ids'

TEST=True

def manual_looks_like_an_x_tests(gen):
  """Some things to check visually, to check against rotation."""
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

def assert_lab(generator, model, _name, steps):
  """Assert that images and labels match."""
  loss_acc = model.evaluate_generator(generator, steps=steps)
  #print(_name, 'acc', loss_acc[1])
  assert loss_acc[1] > 0.90, loss_acc[1]

class GenTest(object):
  """Class to hold original state and check against it."""

  def __init__(self, gen_fact):
    # Store copy of label list in original order
    self.orig_labels = gen_fact.records.label.copy()

  def assert_same(self, gen_f, model, message=None):
    if TEST:
      if message:
        print(message)
    # Check ids have same labels as originally
    self.assert_lab_id(gen_f)

    # Check images and labels agree
    assert_lab(gen_f.train(), model, 'train', gen_f.train_batches + 20)
    assert_lab(gen_f.valid(), model, 'valid', gen_f.valid_batches + 20)

  def assert_lab_id(self, gen_f):
    """Check ids have same labels as originally"""
    gen_ids = gen_f.records.id.copy()
    gen_labels = gen_f.records.label.copy()
    if TEST:
      print('orig:', self.orig_labels[gen_ids][0:30])
      print('gen :', gen_labels[0:30])
    assert np.all(self.orig_labels[gen_ids] == gen_labels)


def main():
  """Test generator output, by use of quickly trained model."""
  # pylint: disable=too-many-locals

  # Get data, create generator
  (x_train, y_train), (_, _) = load_data()
  gen_fact = GenFactory(x_train, y_train, 128)

  # Assert image ids are undisturbed
  assert np.all(gen_fact.records.id[:100] == np.arange(100)), (
    gen_fact.records.id[:20])

  # Create tester, check works initially
  genTest = GenTest(gen_fact)
  genTest.assert_lab_id(gen_fact)

  gen_fact.randomize()

  #manual_looks_like_an_x_tests(gen_fact)
  max_is_correct(gen_fact)

  #return
  # Crude model to train
  model_logit = OurCNN(IM_SZ, IM_C, NUM_LABELS, cnn_name=CNN_NAME)

  # Make train model, wrapping model_logit in a softmax
  place_img = Input(shape=INPUT_SHAPE, name='img')
  lay_logit = model_logit(place_img)
  model_soft = Model(inputs=place_img,
                     outputs=Activation('softmax')(lay_logit))
  model_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
                     optimizer=OPTIMIZER, metrics=['accuracy'])

  # Train
  history = model_soft.fit_generator(# keras.callbacks.History
    gen_fact.train(), gen_fact.train_batches,
    #validation_data=gen_fact.valid(), validation_steps=gen_fact.valid_batches,
    epochs=EPOCHS, verbose=VERBOSE,)

  # assert trained accuracy is good
  #print('history', model_soft.metrics_names, history.history, '\n')
  assert history.history['acc'][-1] > 0.90, history.history

  genTest.assert_same(gen_fact, model_soft, 'after train')

  # Randomize data
  gen_fact.randomize()
  # Test same
  genTest.assert_same(gen_fact, model_soft, 'after randomize')

  # Randomize data again
  gen_fact.randomize()
  # Test same
  genTest.assert_same(gen_fact, model_soft, 'after 2nd randomize')

  print('save randomize, load test')
  # Save labels to array
  current_labels = gen_fact.records.id[:20].copy()
  print('current first id\n', current_labels)
  print('current first labels\n', gen_fact.records.label[:20])
  # Save ids to disk
  with open(TEMP_PERMUTE_FILE, 'w') as out_f:
    gen_fact.save_ratio_perm(out_f)
  # Randomize data
  gen_fact.randomize()
  # Load ids
  with open(TEMP_PERMUTE_FILE, 'r') as in_f:
    gen_fact.load_ratio_perm(in_f)
  # Test restored to saved
  new_labels = gen_fact.records.id[:20].copy()
  print('new first labels\n', new_labels)
  print('new first labels\n', gen_fact.records.label[:20])
  assert np.all(current_labels == new_labels)


  print('Asserts passed')

if __name__ == '__main__':
  main()
  print('done.')
