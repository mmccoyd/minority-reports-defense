## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Code to playwith an learn datasets API.


# Create
- from_generator(generator, output_shapes, output_types, args)
- from_tensor_slices(tensors) -> element from each slice
- from_tensors(tensors) -> just one element
- range(*args)  # start, stop, step
- list_files(pattern, shuffle, seed)
- zip(datasets)


# Select
- skip(count) -> DS that skips count from this DS
- take(count) -> DS with at most count from this DS
- filter(predicate) -> DS when predicate is true
- concatenate(dataset) -> DS of this then other

# Map
- map(map_func)
- reduce(initial_state, reduce_func) -> nested Tensor structure
- flat_mpa(map_func) apply map and then flatten
- interleave(map_func, cycle_legth, block_length)


# Shuffle/repeat
- repeat(count) -> DS repeating this count times
- shuffle(buffer_size, reshuffle_each_iteration) -> DS

# Batch
- batch(batch_size) batch elements into batches
- padded_batch(batch_size, padded_shapes) paddes uneven shapes to same shape
- window(size, shift, stride) -> DS of window DSs


# Iterator
- __iter__() -> python iterator
- make_initializable_iterator()
- make_one_shot_iterator()




# Meta
- apply(transform_func) -> DS   # transform_func(DS) -> DS


# Efficiency
- prefetch(buffer_size) - DS with prefetched elements
- cache(filename='') # Cache to disk or memory

# Options
- options() -> options of DS and inputs
- with_options
"""

import numpy as np
import tensorflow as tf
from tensorflow.data import Dataset

tf.enable_eager_execution()

def ds_info(dset: tf.data.Dataset):
  """Print dataset details."""
  print('{}\n{}\n{}'.format(
    dset.output_classes, dset.output_shapes, dset.output_types))

# DS from tensor slices
one = np.full((10, 2), 1)
two = np.full((10, 2), 2)
lab = np.full(10, True)
d1 = Dataset.from_tensor_slices((one, lab))
print(d1)

# Map
double = lambda x: 2 * x
four = Dataset.from_tensor_slices(two).map(double)


# Generator
cache_size = 20
image_shape = (7, 7, 1)
sparsity = np.ones((cache_size,) + image_shape[:2] + (1,), dtype=np.float32)
print('spacity shape', sparsity.shape)

def gen():
  """Yield, the same, mask."""
  while True:
    yield sparsity[0]

g = gen()

for m in g:
  print(m.shape)
  break

sparse = Dataset.from_generator(
  gen,
  tf.int32,
  output_shapes = tf.TensorShape([7,7,1])
)
