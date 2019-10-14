## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Test of decorator in class with tf.keras.

Using functools.wrap does not do the whole job.
tf.keras looks at method arg names.
wrapt.decorator does do the whole job.
"""

import inspect

from lib.layer.ones import OnesLayer  # which uses decorators

SHAPE = (7, 7, 1)


if __name__ == '__main__':

  fn_build = OnesLayer.build
  fn = OnesLayer.call

  # Signatures
  print('get full:  ', inspect.getfullargspec(fn))
  print('signature: ', inspect.signature(fn))
  print('sig wrap:  ', inspect.signature(fn, follow_wrapped=True))

  print('call() type', type(fn))
  print('build() type', type(fn_build))


  # OnesLayer
  one_lay = OnesLayer(SHAPE[:2] + (1,))
