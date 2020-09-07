## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Layers that create some masks and grids of them. Plus some utils."""

# The basic level
from .util import occlude_size
from .coords_grid import CoordsGrid2D
from .mask_sparse import MaskSparse2D


# TODO from .mask_rand import MaskRand
from .mask_ones import MaskOnes

# The all together level
from .mask_grid import MaskGrid2D
