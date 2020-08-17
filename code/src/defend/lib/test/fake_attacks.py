## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Create all max-size fake attack images. 1D."""

from typing import Tuple, Union

import tensorflow as tf

#@tf.function
def fake_attacks_1D(feature_shape: Union[Tuple[int, int], tf.TensorShape],
                    patch: int) -> tf.Tensor:
  """Create all max-size fake attack images, 1D.

  Args:
  - feature_shape: [cols, channels] in pixels
  - patch: size of patch in pixels

  Input channels is ignored, output has one channel.

  `1`s are the hostile patch; `0`s are benign.

  We only create max-size attacks as smaller attacks are defended against
  if max-size attacks are.

  Example:
    >>> attacks = fake_attacks_1D(feature_shape=(8, 3), patch=3)
    >>> attacks.shape
    TensorShape([6, 8, 1])

    >>> tf.cast(tf.squeeze(attacks), dtype=tf.uint8)
    <tf.Tensor: shape=(6, 8), dtype=uint8, numpy=
    array([[1, 1, 1, 0, 0, 0, 0, 0],
           [0, 1, 1, 1, 0, 0, 0, 0],
           [0, 0, 1, 1, 1, 0, 0, 0],
           [0, 0, 0, 1, 1, 1, 0, 0],
           [0, 0, 0, 0, 1, 1, 1, 0],
           [0, 0, 0, 0, 0, 1, 1, 1]], dtype=uint8)>
  """
  # Convert inputs
  feature_shape = tf.TensorShape(feature_shape)
  patch = tf.convert_to_tensor(patch)

  cols = feature_shape[0]
  #tf.print(cols)

  # Attack of ones then zeros
  base_attack = tf.concat((tf.ones((patch, 1), dtype=tf.float32),
                           tf.zeros((cols - patch, 1), dtype=tf.float32)),
                          axis=0)
  # Roll for all the possible corners
  corners = tf.range(cols - patch + 1)
  rolled = tf.map_fn(lambda cor: tf.roll(base_attack, shift=cor, axis=0),
                     corners, fn_output_signature=tf.float32, name='sparsemap')

  return rolled
