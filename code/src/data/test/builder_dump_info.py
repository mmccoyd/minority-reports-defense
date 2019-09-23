## Copyright (C) 2109 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Dump shapes of builder."""

from types import SimpleNamespace

import tensorflow as tf
tf.compat.v1.enable_eager_execution()  # Set eager at package before any code

from ..builder import DatasetBuilder

cfg = SimpleNamespace(dataset='mnist', reps=2, data_seeds=[0, 1])
train_ratio = 0.1
BATCH_SIZE = 32

def main(cfg):

  # Data: Get batchs of images, labels.
  builder = DatasetBuilder(cfg, train_ratio=train_ratio)
  data_sets = builder.as_dataset(rep=0, batch_size=BATCH_SIZE)
  train_batches = builder.info.splits['train'].num_examples // BATCH_SIZE
  eval_batches = builder.info.splits['validation'].num_examples // BATCH_SIZE


  print('Data: Builder', builder)
  as_data = builder.as_data(rep=0)
  print('Data:')
  for name in ['train', 'validation', 'test']:
    imgs, labs = as_data[name]
    print('  ', name, imgs.dtype, labs.dtype)
  print('Train dataset', data_sets['train'])
  print('Valid dataset', data_sets['validation'])
  print('batches train', train_batches)
  img, lab = next(iter(data_sets['train']))   # img is an EagerTensor
  #(img, spa), lab = next(iter(data_sets['train']))
  #print('Train first batch, shapes', img.shape, spa.shape, lab.shape)
  print('Batches train', tf.data.experimental.cardinality(data_sets['train']))
  print('  val', tf.data.experimental.cardinality(data_sets['validation']))

if __name__ == '__main__':
  print('Eager execution:', tf.executing_eagerly())
  assert tf.executing_eagerly()
  main(cfg)
