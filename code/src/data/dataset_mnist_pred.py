## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>,
##                          Neil Shah <neilshah430@berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""MNIST prediction grids as a data source for classification."""

import configparser
import os.path

import numpy as np

import data
import data.dataset
import data.set_mnist_pred
import hinton_predict

class DatasetMnistPred(data.dataset.Dataset):
  """MNIST predictions dataset that makes randomized generator factories."""

  def __init__(self, store_base: str,  # source of validation predictions
               save: bool = False, trim: int = None, ratio: float = None):
    """Set defaulted dataset properties. Store trim."""
    #pylint: disable=unused-argument
    super().__init__(store_base)
    self._valid_base = "../../results/store_base"   # HACK
    self._attack_base = "../../results/attack_base"   # HACK
    self._name = data.set_mnist_pred.NAME  # should be class
    self._shape = data.set_mnist_pred.SHAPE  # should be class
    self._num_labels = data.set_mnist_pred.NUM_LABELS  # should be class
    self._rec_type = data.set_mnist_pred.REC_TYPE  # should be class

    self._num_train = None # as need to find from input data

    self._train_ratio = 0.9 # HACK if not ratio else ratio
    if False:
      cfg = configparser.ConfigParser()
      cfg['Data'] = {'dataset': self._name,
                     'num train/valid': self._num_train,  # might fail
                     'ratio': str(self._train_ratio),}

      # this may need to change for prediction
      with open(os.path.join(store_base, data._DATASET_FILE),
                'w') as configfile:
        cfg.write(configfile)

  @staticmethod
  def _transform(_images: np.ndarray) -> np.ndarray:
    """Transform prediction grid into top n prediction and pad."""
    return 1

  def new_gen_factory(self, rep: int): # -> GenFactoryBase
    """Create generators for training."""
    # Get predictions from storebase for validation and attack
    valid_pred_grid, attack_pred_grid = data.set_mnist_pred.load_data(
      self._valid_base, self._attack_base)
    print("SHAPE of attacks", attack_pred_grid.shape)
    # concatenate data, transform that data
    combined_pred_grid = np.concatenate([valid_pred_grid, attack_pred_grid],
                                        axis=0)
    transformed_pred_grid = hinton_predict.execute_transform(combined_pred_grid)
    # concatenate the data and label
    valid_labels = np.zeros(shape=(len(valid_pred_grid)))
    attack_labels = np.ones(shape=(len(attack_pred_grid)))
    combined_labels = np.concatenate([valid_labels, attack_labels], axis=0)
    # Create
    gen_fact = data.generator.GenFactory(transformed_pred_grid, combined_labels,
                                         self._rec_type,
                                         train_ratio=self._train_ratio)

    #Randomize and save permutation
    gen_fact.randomize()
    data.dataset._save_permutation(self._store_base, rep, self._name,
                                   gen_fact.records)

    self._assert_properties(gen_fact)
    return gen_fact

  # No load factory at this time
