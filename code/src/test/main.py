## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Test that we have the right version of tensorflow and keras"""

import tensorflow as tf
import keras

print('tensorflow version', tf.__version__)
assert tf.__version__ == '1.1.0', tf.__version__

print('keras version', keras.__version__)
assert keras.__version__ == '2.0.4', keras.__version__
