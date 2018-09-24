## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
GTSRB generator (re)creation, with consistent permutation of data.

- Specializes:
  - properties: name, shape, num_labels, and rec_type.
  - methods: new_generator_factory and load_generator_factory.

GTSRB train ratio will be rounded as needed to keep tracks together.
"""

import data.dataset
import data.generator_gtsrb
import data.set_gtsrb

DEBUG = True

class DatasetGtsrb(data.dataset.Dataset):
  """GTSRB dataset that makes randomized generator factories."""
  _name = data.set_gtsrb.NAME
  _shape = data.set_gtsrb.SHAPE
  _num_labels = data.set_gtsrb.NUM_LABELS
  _rec_type = data.set_gtsrb.REC_TYPE


  def __init__(self, store_base: str,
               trim: int = None, ratio: float = None,
               save: bool = False,):
    """Set dataset properties. Store trim."""
    if DEBUG:
      print('dataset_gtsrb.py args:', store_base, trim, ratio, save, flush=True)

    super().__init__(store_base)

    self._num_train = data.set_gtsrb.NUM_TRAIN if not trim else trim
    self._train_ratio = 0.9 if not ratio else ratio

    if save:
      self._save_config()

  def new_gen_factory(self, rep: int): # -> GenFactoryBase
    """Create generators for training. Save randomization of data."""
    # Create with dataset  (pass set_XX.load results to GenFactory.__init__)
    (x_train, y_train, track_train), (_x_test, _y_test, _track_test) = (
      data.set_gtsrb.load_data(self._num_train))
    gen_fact = data.generator_gtsrb.GenFactory(x_train, y_train,
                                               track_train,
                                               self._rec_type,
                                               train_ratio=self._train_ratio)

    # Randomize and save permutation
    # TODO check ramdomize across repetitions, init does randomize befor split
    # gen_fact.randomize()

    # TODO FIX
    #data.dataset._save_permutation(
    # self._store_base, rep, self._name, gen_fact.records)

    # TODO fix - fails if do trim self._assert_properties(gen_fact)
    return gen_fact

  def load_gen_factory(self, rep: int):
    raise NotImplementedError()
