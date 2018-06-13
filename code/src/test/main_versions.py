## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Test that we have the right version of tensorflow and keras"""
# Started with tensorflow 1.1.0  keras 2.0.4

import numpy as np
import tensorflow as tf
import keras

print('numpy:', np.__version__)
assert np.__version__ == '1.13.1', np.__version__

print('tensorflow:', tf.__version__)
assert tf.__version__ == '1.2.1', tf.__version__

print('keras:', keras.__version__)
assert keras.__version__ == '2.0.6', keras.__version__
