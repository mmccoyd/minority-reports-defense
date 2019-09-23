## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Exercise DatasetBuilder to test partial last batch handling."""

from types import SimpleNamespace

import tensorflow as tf

from ..builder import DatasetBuilder

cfg = SimpleNamespace(dataset='mnist', reps=2, data_seeds=[0, 1])

def test_ratio_batches(builder: DatasetBuilder, batch_size: int):
  print('Batch size:', batch_size)

  # Datasets
  d_sets = builder.as_dataset(rep=0, batch_size=batch_size, augment=True)
  d_info = builder.info

  for part in ['train', 'validation', 'test']:
    exam = d_info.splits[part].num_examples
    full = d_info.splits[part].num_examples // batch_size
    reman = d_info.splits[part].num_examples % batch_size
    print(f'{part} with {exam}, batches {full}, remainder {reman} ... ', end='',
          flush=True)

    # Iterators
    d_set = d_sets[part].repeat()
    train_iter = tf.compat.v1.data.make_initializable_iterator(d_set)
    sess = tf.compat.v1.keras.backend.get_session()
    sess.run(train_iter.initializer)

    batches = d_info.splits[part].num_examples // batch_size

    next_element = train_iter.get_next()
    for i in range(2 * batches + 2):
      elem = sess.run(next_element)
      assert elem[1].shape == (batch_size,), f'fail at {i}'
    print(f'done at {i}')

def main():
  """Exercise for several ratios and batch sizes."""
  for ratio in [.33, .7, .9]:
    print(f'Ratio: {ratio}')
    builder = DatasetBuilder(cfg, train_ratio=ratio)

    for batch_size in [8, 16, 32, 64]:
      test_ratio_batches(builder, batch_size)

if __name__ == '__main__':
  main()
