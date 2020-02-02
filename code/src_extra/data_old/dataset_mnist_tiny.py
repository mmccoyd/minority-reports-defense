## Copyright (C) 2017, 2018, 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
MNISTTiny dataset
"""

import numpy as np

import data.dataset
import data.generator
import data.set_mnist
import data.set_mnist_tiny

class DatasetMnistTiny(data.dataset.Dataset):
  """Tiny MNIST dataset that makes randomized generator factories."""
  _name = data.set_mnist_tiny.NAME  # should be class
  _shape = data.set_mnist_tiny.SHAPE  # should be class
  _num_labels = data.set_mnist_tiny.NUM_LABELS  # should be class
  _rec_type = data.set_mnist_tiny.REC_TYPE  # should be class

  def __init__(self, store_base: str,
               trim: int = None, ratio: float = None,
               new: bool = False,):
    """Set dataset properties. Store trim."""
    super().__init__(store_base)
    self._num_train = data.set_mnist_tiny.NUM_TRAIN if not trim else trim
    self._train_ratio = 0.9 if not ratio else ratio
    if new:
      self._save_config()

  def get_gen_factory(self, rep: int, new: bool = False): # -> GenFactoryBase
    """Make factory. Saving or loading randomization sequence."""
    # Load data
    (x_train, y_train), (_x_test, _y_test) = (data.set_mnist.load_data(
      self._num_train))

    # Hack data to just center 20x20, center of every 3th
    x_train = x_train[:, 4:24:3, 4:24:3]
    _x_test = _x_test[:, 4:24:3, 4:24:3]

    # Init factory
    gen_fact = data.generator.GenFactory(x_train, y_train, self._rec_type)

    if new:
      # Randomize and save permutation
      gen_fact.randomize()
      data.dataset._save_permutation(self._store_base, rep, self._name,
                                     gen_fact.records)
    else:
      # Get permutation and randomize
      perm, _val_start = data.dataset._load_permutation(self._store_base, rep)
      gen_fact.randomize(np.array(perm))

    self._assert_properties(gen_fact)
    return gen_fact
