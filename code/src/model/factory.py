## Copyright (C) 2018-2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Create model from dataset name; a dispatch function, isolates imports.
"""
import os

import client_model.cifar10.simple

import client_model.fashion_mnist.deotte
import client_model.fashion_mnist.vgg

import client_model.mnist.dense
import client_model.mnist.deotte
import client_model.mnist.sparse

import model

# TODO change from_config_file to from_config dict??

CLASS = {
    #'mnist_tiny': client_model.model_mnist_tiny.LeNet,

    #'mnist': client_model.mnist.single.BatchNormSingle, # for debugging
    'mnist': client_model.mnist.deotte.DeotteConvPoolSparse,

    #'fashion_mnist': client_model.fashion_mnist.deotte.DeotteSparse,
    'fashion_mnist': client_model.fashion_mnist.vgg.VGGSparse,

    'cifar10': client_model.cifar10.simple.Simple,

    #'gtsrb': client_model.model_gtsrb.GtsrbSparse,

    #'mnist_pred': client_model.model_mnist_pred.MnistPredCNN,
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


  ret = CLASS[dataset]()

  print('{}.{}'.format(type(ret).__module__, type(ret).__name__))

  # Save parameters to file
  if save:
    with open(os.path.join(store_base, model._CNN_CONF), 'w') as conf_file:
      conf_file.write(f'{ret.input_shape} {type(ret).__name__}')

  return ret
