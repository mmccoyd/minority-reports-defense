## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Create model from dataset name; a dispatch function, isolates imports.
"""

import model.model_mnist
import model.model_mnist_tiny
import model.model_mnist_pred
import model.model_gtsrb

CLASS = {'MNIST': model.model_mnist.MnistCNN,
         'MNIST_TINY': model.model_mnist_tiny.MnistTinyCNN,
         'MNIST_PRED': model.model_mnist_pred.MnistPredCNN,
         'GTSRB': model.model_gtsrb.GtsrbCNN,}

def make(dataset: str, save=True, conf_file=None, initial_weights_dir=None
         ): # -> Keras Model
  """
  Return CNN model based on dataset name, and possibly saved config parameters.

  Usage:
    Create from default parameters, and save them:
      cnn = model.factory.make('MNIST', save=True)

    Recreate from saved parameters:
      cnn = model.factory.make('MNIST', conf_file='Foo')

  The config save is more about documenting what model structure was used.
  We do not really use the flexibility beyond this.
  Hence not exposing passing parameters through this factory.
  """
  if conf_file:
    return CLASS[dataset].fromconfigfile(conf_file)

  return CLASS[dataset](save=save, initial_weights_dir=initial_weights_dir)
