## generator.py -- Test the generator code
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

import numpy as np

from data.generator import MyGen
from data.mnist import load_data

from data.util import print_imgs_in_rows

def main():
  """Test generator output, by eye."""
  # pylint: disable=too-many-locals
  #import adml.mnist.data.emnist as emnist # for raw data
  #import adml.mnist.data.mod as mod # to relabel

  # Get data
  (x_train, y_train), (_, _) = load_data()

  # Turn into generator
  gen = MyGen(x_train, y_train, 128)
  gen.randomize()
  data = None

  # Print some labels
  # Test as two returns
  for name, flow in [
      ('train', gen.train()),
      ('valid', gen.valid()),
    ]:
    for imgs, labels in flow:
      print(name, end=' ')
      print(' '.join(['{:>2d}'.format(lab) for lab in labels[:40]]))
      print_imgs_in_rows(imgs[:5])
      break
  # Test as array returns
  for name, flow in [
      ('train', gen.train(False)),
      ('valid', gen.valid(False)),
    ]:
    for im_lab in flow:
      imgs = im_lab[0]
      labels = im_lab[1]
      print(name, end=' ')
      print(' '.join(['{:>2d}'.format(lab) for lab in labels[:40]]))
      print_imgs_in_rows(imgs[:5])
      break
  # Assert tests
  for name, flow, exp_max, batches in [
      ('train', gen.train(False), 10, gen.train_batches),
      ('valid', gen.valid(False), 10, gen.valid_batches),
    ]:
    bat = 0
    print(name, end=' ')
    for im_lab in flow:
      labels = im_lab[1]
      max_lab = np.max(labels)
      print(max_lab, end=' ')
      assert max_lab <= exp_max, (max_lab, exp_max)
      bat += 1
      if bat == batches:
        print()
        break


if __name__ == '__main__':
  main()
