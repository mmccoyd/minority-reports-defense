## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Print versions of OS, python, tensorflow, keras, etc.

Check verisons relative to current CodeOcean, Ubunto 16.04.

Started with tensorflow 1.1.0,  keras 2.0.4
"""

CO_PYTHON = '3.6.6'
CO_TENSORFLOW = '1.10.0'
CO_KERAS = '2.2.0'

def main():
  import os
  name = os.uname()
  print('os: release', name.release, '  version: ', name.version, flush=True)

  from subprocess import call
  #with open('/usr/local/cuda/version.txt') as foo:
  #    print(foo.read())

  import platform # to get python version. Ubuntu 16.04 has python 3.5.2
  print('python:', platform.python_version(), flush=True)

  #import pip  # latest 18.1
  #print('pip:', pip.__version__, flush=True)

  import numpy as np # latest 1.15.2 dated September 2018
  print('numpy:', np.__version__, flush=True)

  import tensorflow as tf  # latest 1.8.0
  print('tensorflow:', tf.__version__, flush=True)

  import keras  # latest 2.2.0
  print('keras:', keras.__version__, flush=True)

  import matplotlib
  print('matplotlib:', matplotlib.__version__, flush=True)

  #assert np.__version__ == '1.15.0', np.__version__
  assert platform.python_version() == CO_PYTHON, (
    CO_PYTHON, platform.python_version())
  assert tf.__version__ == CO_TENSORFLOW, (CO_TENSORFLOW, tf.__version__)
  assert keras.__version__ == CO_KERAS, (CO_KERAS, keras.__version__)

  print('Version test complete.', flush=True)

if __name__ == '__main__':
  main()
