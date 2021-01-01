## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Builder and dataset created as expected: image size, batch, shape."""

import pytest

from data import builder_tfds

IMG_SZ = 30
BATCH_SZ = 20

@pytest.fixture(params=['mnist', 'fashion_mnist', 'cifar10'])
def my_builder(request):
    """Create builder."""
    dataset_name = request.param
    return builder_tfds.DatasetBuilder(dataset_name, IMG_SZ, None)

@pytest.fixture
def my_datasets(my_builder):
    """Create dataset from builder."""
    rep = 1
    preproc = lambda img, lab: (img, lab)
    return my_builder.as_dataset(rep, BATCH_SZ, preproc)


def test_builder(my_builder):
    """Databuilder can be created."""
    print(my_builder)


def test_dataset(my_datasets):
    """Dataset can be created."""
    print(my_datasets)


def test_images(my_datasets):
    """Images are of requested batch, size and square."""
    for images, labels in my_datasets['train'].take(3):
        assert images.shape[0] == BATCH_SZ
        assert images[0].shape[:2] == (IMG_SZ, IMG_SZ)

# TODO
# mean, max/min/stddv
