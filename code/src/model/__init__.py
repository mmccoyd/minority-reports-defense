## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Models and factory for them."""

import model.mnist
import model.tinymnist

def factory(dataset: str, save=True):
  """
  Return CNN model based on dataset.

  Usage:
    cnn = model.factory('MNIST', save)

  """
  if dataset == 'TINYMNIST':
    return model.tinymnist.TinyMnistCNN(save=save)

  if dataset == 'MNIST':
    return model.mnist.MnistCNN(cnn_name='LeNet', save=save)

  raise ValueError('Invalid dataset name', dataset)
