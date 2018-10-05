## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
MNIST generator (re)creation, with consistent permutation of data.

- Specializes:
  - properties: name, shape, num_labels, and rec_type.
  - methods: new_generator_factory and load_generator_factory.
"""

import numpy as np

import data.dataset
import data.generator
import data.set_mnist

DEBUG = True

class DatasetMnist(data.dataset.Dataset):
  """MNIST dataset that makes randomized generator factories."""
  _name = data.set_mnist.NAME
  _shape = data.set_mnist.SHAPE
  _num_labels = data.set_mnist.NUM_LABELS
  _rec_type = data.set_mnist.REC_TYPE

  def __init__(self, store_base: str,
               trim: int = None, ratio: float = None,
               save: bool = False,):
    """Set dataset properties. Store trim."""
    if DEBUG:
      print('dataset_mnist.py args:', store_base, trim, ratio, save, flush=True)

    super().__init__(store_base)

    self._num_train = data.set_mnist.NUM_TRAIN if not trim else trim
    self._train_ratio = 0.9 if not ratio else ratio

    if save:
      self._save_config()

  def new_gen_factory(self, rep: int): # -> GenFactoryBase
    """Create generators for training. Save randomization of data."""
    # Create with dataset. Pass set_XX.load results to GenFactory.__init__
    (x_train, y_train), (_x_test, _y_test) = (
      data.set_mnist.load_data(self._num_train))
    gen_fact = data.generator.GenFactory(x_train, y_train,
                                         self._rec_type)

    # Randomize and save permutation
    gen_fact.randomize()
    data.dataset._save_permutation(
      self._store_base, rep, self._name, gen_fact.records)

    self._assert_properties(gen_fact)
    return gen_fact

  def load_gen_factory(self, rep: int):
    """Create generator based on rep's permutation file."""
    # Get permutation
    perm, _ = data.dataset._load_permutation(self._store_base, rep)

    # Create with dataset and permutation
    (x_train, y_train), (_x_test, _y_test) = (
      data.set_mnist.load_data(self._num_train))
    gen_fact = data.generator.GenFactory(x_train, y_train, self._rec_type,
                                         train_ratio=self._train_ratio)
    gen_fact.randomize(np.array(perm))

    self._assert_properties(gen_fact)
    return gen_fact
