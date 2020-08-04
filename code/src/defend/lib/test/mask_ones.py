## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Smoke test mask_ones layer."""

import numpy as np
import tensorflow as tf

from defend.lib import mask_ones

SIZE = 8

def main():
  """Print masks produced by layer."""
  # Create layer
  lay_ones = mask_ones.MaskOnes((SIZE, SIZE))

  # Check output shape
  lay_ones.compute_output_shape(1)

  # Input
  input_dummy = np.arange(4)

  # Layer results
  masks = lay_ones(input_dummy)

  print(f'Masks shape {masks.shape}')
  print('Squeezed Masks\n'
        f'{tf.squeeze(masks)}')

if __name__ == '__main__':
  main()
  print('Done smoke.')
