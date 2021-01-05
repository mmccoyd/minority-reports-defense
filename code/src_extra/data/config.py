## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Constants for package."""

from types import SimpleNamespace
import tensorflow as tf

DEFAULT_BATCH_SZ: int = 64
"""Batch size for augmented data generator."""

SETS = {
  'mnist': SimpleNamespace(
    dataset=tf.keras.datasets.mnist, num_train=60000),
  'fashion_mnist': SimpleNamespace(
    dataset=tf.keras.datasets.fashion_mnist, num_train=60000),
  'cifar10': SimpleNamespace(
    dataset=tf.keras.datasets.cifar10, num_train=50000),
}
"""td.keras.datasets we handle."""
