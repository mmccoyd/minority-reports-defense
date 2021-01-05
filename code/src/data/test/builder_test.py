## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Builder and dataset created as expected: image size, batch, shape."""

import pytest

from data import builder2

IMG_SZ = 30
BATCH_SZ = 20


@pytest.fixture(params=["mnist", "fashion_mnist", "cifar10"])
def my_builder(request):
    """Create builder."""
    return builder2.DatasetBuilder(name=request.param, image_size=IMG_SZ)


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


def test_info(my_builder):
    """Reported size is as requested."""
    assert my_builder.info.features["image"].shape[:-1] == (IMG_SZ, IMG_SZ)


def test_images(my_datasets):
    """Images are of requested size, square and batch."""
    for split in ["train", "validation"]:
        for images, labels in my_datasets[split].take(3):
            assert images[0].shape[:2] == (IMG_SZ, IMG_SZ)
            assert images.shape[0] == BATCH_SZ


# def test_splits(my_datasets):  test disjoint
#    print(my_datasets['validation'].cardinality())
#    assert False

# TODO
# mean, max/min/stddv
