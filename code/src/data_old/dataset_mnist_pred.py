## Copyright (C) 2017, 2018, 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>,
##                                Neil Shah <neilshah430@berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
MNIST prediction grids as a data source for classification.

Before providing data, converts:
- softmax predictions to one hot predictions,
- n channel 'image' to a 5 most common channel image.

Reads benign and attack from ../../results/store_base[_attack].
"""

import numpy as np # for type annotation

import data.dataset
import data.set_mnist_pred
import data.hinton_grid_transform

DEBUG = True

ONE_HOT = True # Normally convert softmax to one hot

class DatasetMnistPred(data.dataset.Dataset):
  """MNIST predictions dataset that makes randomized generator factories."""

  def __init__(self, store_base: str,  # source of validation predictions
               new: bool = False, trim: int = None, ratio: float = None):
    """Set defaulted dataset properties. Store trim."""
    #pylint: disable=unused-argument
    super().__init__(store_base) # store_base to put config/shuffle data

    # Dataset source: benign and attack base, where read input 'images'
    self._benign_base = "../../results/store_base"
    self._attack_base = "../../results/store_base_attack"

    # Dataset metadata
    self._name = data.set_mnist_pred.NAME  # should be class
    self._shape = data.set_mnist_pred.SHAPE  # should be class
    self._num_labels = data.set_mnist_pred.NUM_LABELS  # should be class
    self._rec_type = data.set_mnist_pred.REC_TYPE  # should be class

    self._num_train = None # as need to find from input data

    self._train_ratio = 0.9 # HACK if not ratio else ratio

    # TODO later, if new, save config with self._save_config()

  @staticmethod
  def _transform(_images: np.ndarray) -> np.ndarray:
    """Transform prediction grid into top n prediction and pad."""
    return 1

  def get_gen_factory(self, rep: int, new: bool = False): # -> GenFactoryBase
    """Create factory for training."""  # No load gen factory at this time
    # Load data, with benign and attack
    (x_train, y_train), (_, _) = data.set_mnist_pred.load_data(
      self._benign_base, self._attack_base, ONE_HOT)
    if DEBUG:
      print("dataset_mnist_pred shape of images", x_train.shape)

    # Transform data
    x_train = data.hinton_grid_transform.execute_transform(x_train)

    if DEBUG:
      print('dataset_mnist_pred: transformed shape {}'.format(
        x_train.shape), flush=True)

    # Init factory
    gen_fact = data.generator.GenFactory(x_train, y_train, self._rec_type,
                                         train_ratio=self._train_ratio)

    if new:
      # Randomize and save permutation
      gen_fact.randomize()
      data.dataset._save_permutation(self._store_base, rep, self._name,
                                     gen_fact.records)
    else:
      assert False, 'unimplemented'

    self._assert_properties(gen_fact)
    return gen_fact
