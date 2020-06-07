## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Smoke test sparse layer."""

import numpy as np
import tensorflow as tf

import defend.lib.coords
import defend.lib.sparse_v3

SIZE = 8
OCCLUDE = 2
BATCH = 15

def main():
  """Print masks produced by sparse layer."""
  # Layers
  coords_layer = defend.lib.coords.Coords(SIZE - OCCLUDE + 1)
  sparse_layer = defend.lib.sparse_v3.SparseLayer((SIZE, SIZE, 3), OCCLUDE)

  # Calculate
  dummy_input = np.arange(BATCH)
  coords = coords_layer(dummy_input)
  masks = sparse_layer(coords)

  # Print
  print(f'Masks shape {masks.shape}')
  print('Squeezed Masks\n'
        f'{tf.squeeze(masks)}')

if __name__ == '__main__':
  main()
  print('Done smoke.')
