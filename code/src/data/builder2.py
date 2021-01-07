## Copyright (C) 2020, 2021 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Normalise, square, resize images. 10-fold splits. Does not augment."""

from types import SimpleNamespace

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow.data.experimental import AUTOTUNE

DS_OPTIONS = tf.data.Options()
DS_OPTIONS.experimental_optimization.apply_default_optimizations = True
DS_OPTIONS.experimental_optimization.map_parallelization = True

SHUFFLE_BUFFER_SIZE = 128
DTYPE_IMG = np.float32


class DatasetBuilder(object):
    """DatasetBuilder wrapper normalizes pixels then squares and resizes image.

        - Constructor takes size to resize images, updates .info accordingly
        - as_dataset():
           - takes function to normalize pixels with
           - gives any of 10 10-fold train/validation splits.
           - caches, shuffles, batches, prefeches

    Usage:
    ```
    builder = DatasetBuilder(name='mnist', image_size=18)
    info = builder.info
    pre_proc = lambda img, lab: (img / 255, lab)
    for rep in range(reps):
      dsets = builder.as_dataset(rep=rep, batch_size=16, pre_proc=pre_proc)
      ...
    ```
    """

    def __init__(self, name: str, image_size: int):
        if name == "imagenette":
            name = "imagenette/full-size-v2"

        self.name = name
        self.builder = tfds.builder(name)
        self.builder.download_and_prepare()
        self.image_size = image_size
        self._info = None

    def as_dataset(
        self, rep: int, batch_size: int, pre_proc=lambda img, lab: (img, lab)
    ):
        """Train and validation datasets for rep'th 10-fold split of train."""
        assert 0 <= rep and rep < 10, rep

        train_ds = self.builder.as_dataset(
            split=f"train[:{rep*10}%]+train[{rep*10+10}%:]", as_supervised=True
        ).with_options(DS_OPTIONS)
        val_ds = self.builder.as_dataset(
            split=f"train[{rep*10}%:{rep*10+10}%]", as_supervised=True
        ).with_options(DS_OPTIONS)
        # MNIST/CIFAR have train/test, Imagenette has train/validation

        return {
            "train": (
                train_ds.map(pre_proc, num_parallel_calls=AUTOTUNE)
                .map(self._square_image, num_parallel_calls=AUTOTUNE)
                .cache()
                .shuffle(SHUFFLE_BUFFER_SIZE)
                .batch(batch_size)
                .prefetch(AUTOTUNE)
            ),
            "validation": (
                val_ds.map(pre_proc, num_parallel_calls=AUTOTUNE)
                .map(self._square_image, num_parallel_calls=AUTOTUNE)
                .batch(batch_size)
                .cache()
                .prefetch(AUTOTUNE)
            ),
        }

    def num_batches(self, batch_size: int):
        """Return training examples // batch_size."""
        return self.info.splits["train"].num_examples // batch_size

    def _square_image(self, image, label):
        """Center crop to largest square. Resize down."""
        # Center crop to largest square
        shape = tf.shape(image)
        height, width = shape[0], shape[1]
        if height < width:
            smaller = height
            offset_height = 0
            offset_width = (width - height) // 2
        else:
            smaller = width
            offset_height = (height - width) // 2
            offset_width = 0
        image = tf.image.crop_to_bounding_box(
            image, offset_height, offset_width, smaller, smaller
        )

        # Resize
        image = tf.image.resize(image, (self.image_size, self.image_size))

        return image, label

    @property
    def info(self):
        """Resized size of images, number of classes and size of splits."""
        if not self._info:
            binfo = self.builder.info
            num_examples = binfo.splits["train"].num_examples
            self._info = SimpleNamespace(
                features={
                    "image": tfds.features.Image(
                        shape=(self.image_size, self.image_size)
                        + (binfo.features["image"].shape[-1],),
                        dtype=DTYPE_IMG,
                    ),
                    "label": tfds.features.ClassLabel(
                        num_classes=binfo.features["label"].num_classes,
                    ),
                },
                splits={
                    "train": SimpleNamespace(
                        num_examples=int(num_examples * 0.9)
                    ),
                    "validation": SimpleNamespace(
                        num_examples=int(num_examples * 0.1)
                    ),
                },
            )
        return self._info

    @property
    def split_description(self):
        return _SPLIT_DESC

    def __repr__(self):
        return (
            self.__class__.__qualname__ + "\n"
            f"  name: {self.builder.info.name}"
            f"  version: {self.builder.info.version}\n"
            f"  features: {self.info.features}\n"
            f"  splits: {self.info.splits}\n"
        )


_SPLIT_DESC = "10-fold splits. i'th decile validation, rest train. [0, ..., 9]"
