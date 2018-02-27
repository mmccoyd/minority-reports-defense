## Copyright (C) 2018, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Exercise the data API as a test.

Run from code/src so results in ../../results/foo.
"""

import os
import os.path

import data
from config import RESULTS_BASE

DATA_STORE = os.path.join(RESULTS_BASE, 'store_test2')

def test_code():

  os.makedirs(DATA_STORE, exist_ok=True)

  dataset = data.factory(DATA_STORE, data.DEFAULT_DATASET, trim=700)

  # Do one repetition of 'experiment'
  gen_fact = dataset.new_gen_factory(0)

  print('Record type', gen_fact.rec_dtype)

  print('Train as record array')
  train = gen_fact.get_data()
  for i in range(10):
    print(train.id[i], train.trueLab[i], train.image[i][9, 0:10, 0])

  print('Valid as record array')
  valid = gen_fact.get_data(from_train=False)
  for i in range(10):
    print(valid.id[i], valid.trueLab[i], valid.image[i][9, 0:10, 0])

  print('Train as gen')
  gen, num_batches = gen_fact.gen(from_train=True), gen_fact.train_batches
  # For one batch from generator
  for i in [0]:
    img, label = next(gen)
    for _, label, img in zip(range(10), label, img):
      print(label, img[9, 0:10, 0])

  # Pretend leave and come back

  print('Reopen store to test later access')
  dataset = data.restore(DATA_STORE)
  print('Train as record array')
  train = gen_fact.get_data()
  for i in range(10):
    print(train.id[i], train.trueLab[i], train.image[i][9, 0:10, 0])


if __name__ == '__main__':
  test_code()
