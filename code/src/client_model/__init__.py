## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Models that we might defend. Layers to help set them up for that."""

from client_model.base import Base
from client_model.sparselayers import SpaConv2D, SpaDepthwiseConv2D
