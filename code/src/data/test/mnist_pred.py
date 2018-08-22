## Copyright (C) 2018, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Exercise set_mnist_pred as a test.

Run from code/src to find data in ../../results/Foo.
"""

import os
import os.path

from config import RESULTS_BASE # aka '../../results'
import data.set_mnist_pred
import data.dataset_mnist_pred

BENIGN_STORE = os.path.join(RESULTS_BASE, 'store_base')
ATTACK_STORE = os.path.join(RESULTS_BASE, 'store_base_attack')

PRED_STORE = os.path.join(RESULTS_BASE, 'dummy_mnist_pred_test_store')
REP = 0

def main():
  
  # Exercise reading dataset
  _ = data.set_mnist_pred.load_data(BENIGN_STORE, ATTACK_STORE)

  # Exercise creating generator
  os.makedirs(PRED_STORE, exist_ok=True)
  dataset = data.dataset_mnist_pred.DatasetMnistPred(PRED_STORE)
  _ = dataset.new_gen_factory(REP)
  
if __name__ == '__main__':
  main()
