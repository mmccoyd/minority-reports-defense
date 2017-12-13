## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Keras models for different datasets, and factory providing them.

Our models add:
- image_size, num_channels, and num_labels for Carlini attack
- inputshape and cnn_name
- model.predict(data) for Carlini attack

"""

import model.gtsrb
import model.mnist
import model.tinymnist

def factory(dataset: str, save=True, conf_file=None): # -> Keras Model
  """
  Return CNN model based on dataset, and possibly saved config parameters.

  Usage:
    Create from default parameters, and save them:
      cnn = model.factory('MNIST', save=True)

    Recreate from saved parameters:
      cnn = model.factory('MNIST', conf_file='Foo')

  The saving is more about documenting what model structure was used.
  We do not really use the flexibility beyond this.
  Hence not exposing passing parameters through this factory.
  """
  if dataset == 'TINYMNIST':
    if conf_file == None:
      return model.tinymnist.TinyMnistCNN(save=save)
    else:
      return model.tinymnist.TinyMnistCNN.fromconfigfile(conf_file)

  if dataset == 'MNIST':
    if conf_file == None:
      return model.mnist.MnistCNN(cnn_name='LeNet', save=save)
    else:
      return model.mnist.MnistCNN.fromconfigfile(conf_file)

  if dataset == 'GTSRB':
    if conf_file == None:
      return model.gtsrb.GtsrbCNN(save=save)
    else:
      return model.gtsrb.GtsrbCNN.fromconfigfile(conf_file)

  raise ValueError('Invalid dataset name', dataset)
