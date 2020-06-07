## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Smoke test coords layer."""

import numpy as np

import defend.lib.coords as coords

SIZE = 28

def main():
  """Print coordinates produced by coords layer."""
  coords_layer = coords.Coords(SIZE)

  coords_layer.compute_output_shape(1)

  dummy_input = np.arange(20)
  print(coords_layer(dummy_input))

if __name__ == '__main__':
  main()
  print('Done smoke.')
