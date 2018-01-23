## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Access to untrained and trained models.

Untrained Keras models for different datasets, and factory providing them.

Our models add:
- image_size, num_channels, and num_labels for Carlini attack
- inputshape and cnn_name
- model.predict(data) for Carlini attack

Stores data as:
  log_train.txt:  with general data
  cnn.conf:  shape of data
  train.conf:  trim, obscure, repeat, epochs
  models<repeat>/
    log_train.txt:  accuracy and confidence values
    model_all_pixels:  model trained on full image
    model_if_tl_x_y:  models trained on obscured images

Provides API so client does not need to know that:


"""

import model.gtsrb
import model.mnist
import model.tinymnist

from model.modelstore import ModelStore

def getmodelstore(directory: str,        # Where to store or was stored
                  dataset: str = None):  # dataset if new
  """Factory for model store."""
  return ModelStore(directory, dataset)


def factory(dataset: str, save=True, conf_file=None,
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
