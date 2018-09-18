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
import data.generatorgtsrb
import data.set_gtsrb

class DatasetGtsrb(data.dataset.Dataset):
  """GTSRB that makes randomized generator factories."""
  _name = data.set_gtsrb.NAME
  _shape = data.set_gtsrb.SHAPE
  _num_labels = 10
  _rec_type = None

  def __init__(self, store_base: str,
               trim: int = None, ratio: float = None,
               save: bool = False,):
    """Set defaulted dataset properties. Store trim."""
    super().__init__()
    _ = store_base, save, trim, ratio
    #self._num_train = 60000 if not trim else trim  # fix
    #self._train_ratio = 0.9   # may change
#
#  def new_gen_factory(self, rep: int): # -> GenFactoryBase
#    """Create generators for training."""
#    # Create with dataset
#    #(x_train, y_train), (_x_test, _y_test) = load_data(self._num_train)
#    gen_fact = data.generator.GenFactoryGtsrb() # add args
#
#    # Randomize and save permutation
#    gen_fact.randomize()
#    perm_save_file = os.path.join(self.store_base_dir,
#                                  PERMUTE_FILE.format(rep=rep))
#    with open(perm_save_file, 'w') as perm_file:
#      gen_fact.save_ratio_perm(perm_file)
#
#    self._assert_properties(gen)
#    return gen_fact
#
#  def load_gen_factory(self, rep: int):
#    """Create generator based on permutation file."""
#    # Create with dataset
#    #(x_train, y_train), (_x_test, _y_test) = load_data(self._gnum_train)
#    gen_fact = data.generator.GenFactoryGtsrb() # add args
#
#    # Load permutation
#    perm_save_file = os.path.join(self.store_base_dir,
#                                  PERMUTE_FILE.format(rep=rep))
#    with open(perm_save_file, 'r') as perm_file:
#      gen_fact.load_ratio_perm(perm_file)
#
#    self._assert_properties(gen_fact)
#    return gen_fact
#
