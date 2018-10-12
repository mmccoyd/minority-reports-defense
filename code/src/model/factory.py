## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Creates model based on dataset name. Just a dispatch function to constructors.
"""

import model.model_mnist
import model.model_mnist_tiny
import model.model_mnist_pred
import model.model_gtsrb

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
  if dataset == 'MNIST_TINY':
    if conf_file is None:
      return model.model_mnist_tiny.MnistTinyCNN(
        save=save,
        initial_weights_dir=initial_weights_dir)

    return model.model_mnist_tiny.MnistTinyCNN.fromconfigfile(conf_file)

  if dataset == 'MNIST':
    if conf_file is None:
      return model.model_mnist.MnistCNN(
        cnn_name='LeNet',
        save=save,
        initial_weights_dir=initial_weights_dir)

    return model.model_mnist.MnistCNN.fromconfigfile(conf_file)

  if dataset == 'MNIST_PRED':
    if conf_file is None:
      return model.model_mnist_pred.MnistPredCNN(
        save=save,
        initial_weights_dir=initial_weights_dir)

    return model.model_mnist_pred.MnistPredCNN.fromconfigfile(conf_file)

  if dataset == 'GTSRB':
    if conf_file is None:
      return model.model_gtsrb.GtsrbCNN(
        save=save,
        initial_weights_dir=initial_weights_dir)

    return model.model_gtsrb.GtsrbCNN.fromconfigfile(conf_file)

  raise ValueError('Invalid dataset name', dataset)
