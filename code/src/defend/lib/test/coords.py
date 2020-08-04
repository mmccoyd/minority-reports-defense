## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Smoke test coords layer."""

import numpy as np

from defend.lib import coords

SIZE = 28

def main():
  """Print coordinates produced by coords layer."""
  # Create layer
  lay_coords = coords.Coords(SIZE)

  # Check output shape
  lay_coords.compute_output_shape(1)

  # Input
  input_dummy = np.arange(20)

  # Layer results
  ten_coords = lay_coords(input_dummy)

  for coord in ten_coords:
    print(coord)

if __name__ == '__main__':
  main()
  print('Done smoke.')
