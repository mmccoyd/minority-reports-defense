## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Fashion MNIST generator (re)creation, with consistent permutation of data.

- Specializes:
  - properties: name, shape, num_labels, and rec_type.
  - methods: new_generator_factory and load_generator_factory.
"""

import numpy as np

import data.dataset
import data.generator
import data.set_fashion

DEBUG = True

class DatasetFashion(data.dataset.Dataset):
  """MNIST dataset that makes randomized generator factories."""
  _name = data.set_fashion.NAME
  _shape = data.set_fashion.SHAPE
  _num_labels = data.set_fashion.NUM_LABELS
  _rec_type = data.set_fashion.REC_TYPE

  def __init__(self, store_base: str,
               trim: int = None, ratio: float = None,
               new: bool = False,):
    """Set dataset properties. Store trim."""
    if DEBUG:
      print('dataset_fashion.py args:', store_base, trim, ratio, new,
            flush=True)

    super().__init__(store_base)
    self._num_train = data.set_fashion.NUM_TRAIN if not trim else trim
    self._train_ratio = 0.9 if not ratio else ratio
    if new:
      self._save_config()

  def get_gen_factory(self, rep: int, new: bool = False): # -> GenFactoryBase
    """Make generator. Saving or loading randomization sequence."""
    # Load data
    (x_train, y_train), (_x_test, _y_test) = (data.set_fashion.load_data(
      self._num_train))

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
