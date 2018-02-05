## Copyright (C) 2018, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Creates model based on dataset name.
"""

import model.gtsrb
import model.mnist
import model.tinymnist

def make(dataset: str, save=True, conf_file=None,
         initial_weights_dir=None): # -> Keras Model
  """
  Return CNN model based on dataset name, and possibly saved config parameters.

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
    if conf_file is None:
      return model.tinymnist.TinyMnistCNN(
        save=save,
        initial_weights_dir=initial_weights_dir)

    return model.tinymnist.TinyMnistCNN.fromconfigfile(conf_file)

  if dataset == 'MNIST':
    if conf_file is None:
      return model.mnist.MnistCNN(
        cnn_name='LeNet',
        save=save,
        initial_weights_dir=initial_weights_dir)

    return model.mnist.MnistCNN.fromconfigfile(conf_file)

  if dataset == 'GTSRB':
    if conf_file is None:
      return model.gtsrb.GtsrbCNN(save=save)

    return model.gtsrb.GtsrbCNN.fromconfigfile(conf_file)

  raise ValueError('Invalid dataset name', dataset)
