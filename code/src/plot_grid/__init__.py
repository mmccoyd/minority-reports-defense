## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Plot/print grids of labels and confidences."""

from .base import tostr
from .pred import Pred  # for prediction grids
from .vote import Vote
from .vote_soft import VoteSoft
