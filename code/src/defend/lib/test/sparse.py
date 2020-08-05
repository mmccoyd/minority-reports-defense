## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Smoke test sparse layer."""

import numpy as np
import tensorflow as tf

from .. import coords as lib_coords
from .. import sparse_v2

SIZE = 6
OCCLUDE = 3
BATCH = 15

one = [(1, 1)]
neg_one = [(-1, -1)]
edges = [(-1, -1),
         (-1, 0),
         (0, -1),
         (0, 0),
         (SIZE-1, SIZE-1),
]



def main():
  """Print masks produced by sparse layer."""

  def make_masks(coords):
    masks = sparse_layer(coords)
    print(f'Masks shape {masks.shape}')
    print('Squeezed Masks\n'
          f'{tf.cast(tf.squeeze(masks), dtype=tf.uint8)}')

  # Layers
  coords_layer = lib_coords.Coords(SIZE - OCCLUDE + 1)
  sparse_layer = sparse_v2.SparseLayer((SIZE, SIZE, 3), OCCLUDE)
  print(sparse_layer)

  make_masks(one)
  make_masks(neg_one)
  make_masks(edges)

if __name__ == '__main__':
  main()
  print('Done smoke.')
