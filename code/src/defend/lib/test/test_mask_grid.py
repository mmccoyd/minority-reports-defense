## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Test several ranges of image, patch, stride."""

import tensorflow as tf
import numpy as np

from defend.lib import mask_grid
from defend.lib.test import fake_attacks


DEBUG = False

"""

For strides: 1, 2, 3, 4, 5:
For size: 28, 29, 30, 31, 32, 33, 34, 35:
For patch: range(1,
- Create mask grid
-


"""

@tf.function
def run(image_size, patch, stride):
  """
  For each attack, is it fully occluded 3 or more times?

  Attack is 000111000000.
  Multiply by grid array.
  Negate result.
  Are three or more results non-zero?
  """
  feature_shape = tf.TensorShape((image_size, 3))

  attacks = fake_attacks.fake_attacks_1D(feature_shape, patch)
  if DEBUG:
    print(f'Attacks {attacks.shape}\n{tf.squeeze(attacks)}')

  masks = mask_grid.MaskGrid1D(feature_shape, patch, stride)(0)
  if DEBUG:
    print(f'Masks {masks.shape}:\n{tf.squeeze(masks)}')

  for attack in attacks:
    #attack = tf.expand_dims(attack, axis=0)
    if DEBUG:
      print(f'Attack {attack.shape}\n {tf.squeeze(attack)}')

    seen = tf.map_fn(lambda mask: mask * attack,
                     masks)

    if DEBUG:
      print(f'Seen {seen.shape}\n{tf.squeeze(seen)}')

    #counts = tf.math.count_nonzero(seen, axis=

#  assert False


def test_foo():
  run(6, 2, 1)
