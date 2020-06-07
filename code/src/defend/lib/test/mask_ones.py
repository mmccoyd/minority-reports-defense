## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Smoke test mask_ones layer."""

import numpy as np
import tensorflow as tf

import defend.lib.mask_ones as mask_ones

SIZE = 8

def main():
  """Print masks produced by layer."""
  ones_layer = mask_ones.MaskOnes((SIZE, SIZE))

  ones_layer.compute_output_shape(1)

  dummy_input = np.arange(4)
  masks = ones_layer(dummy_input)
  print(f'Masks shape {masks.shape}')
  print('Squeezed Masks\n'
        f'{tf.squeeze(masks)}')

if __name__ == '__main__':
  main()
  print('Done smoke.')
