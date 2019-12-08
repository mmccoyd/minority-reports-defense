## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Create model from dataset name; a dispatch function, isolates imports.
"""

import model.model_cifar10
import model.model_fashion
import model.model_mnist
import model.model_mnist_single
#import model.model_mnist_tiny
#import model.model_mnist_pred
#import model.model_gtsrb

# TODO change from_config_file to from_config dict??

CLASS = {
    #'mnist_tiny': model.model_mnist_tiny.LeNet,
    #'mnist': model.model_mnist_single.BatchNormSingle, # for debugging
    'mnist': model.model_mnist.DeotteConvPoolSparse,
    'fashion_mnist': model.model_fashion.ResNetSparse,
    'cifar10': model.model_cifar10.Simple,

    #'gtsrb': model.model_gtsrb.GtsrbSparse,

    #'mnist_pred': model.model_mnist_pred.MnistPredCNN,
}

def make(dataset: str, save=True, store_base: str = None, conf_file=None,
         ): # -> Keras Model
  """
  Return CNN model based on dataset name, and possibly saved config parameters.

  Args:
   save: whether to save the config file
   config: a config file

  # Examples
  ```
    Create from default parameters, and save them:
      cnn = model.factory.make('MNIST', save=True)

    Recreate from saved parameters:
      cnn = model.factory.make('MNIST', conf_file='Foo')
  ```

  # Config save for documentation
  The config save is more about documenting what model structure was used.
  We do not really use the flexibility beyond this.
  Hence not exposing passing parameters through this factory.
  """
  if conf_file:
    return CLASS[dataset].fromconfigfile(conf_file)

  return CLASS[dataset](save=save, store_base=store_base)
