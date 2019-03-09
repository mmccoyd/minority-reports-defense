## Copyright (C) 2017, 2018, 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Print versions of OS, python, tensorflow, keras, etc.
"""

import importlib

CO_PYTHON = '3.6.6'
CO_TENSORFLOW = '1.10.0'
CO_KERAS = '2.2.0'

def ver(module):
  """Return module stat."""
  return  module.__version__

"""Modules to report on."""
modules = [  # [(module-name, reporting function)]
  ('platform', lambda x: 'python version: ' + x.python_version()),
  ('tensorflow', ver),
  ('tensorflow.keras', ver),
  ('keras', ver),
  ('numpy', ver),
  ('matplotlib', ver),
  ('pip', ver),
]

def main():

  # Import models, print module stats
  for name, fun in modules:
    try:
      module = importlib.import_module(name)
      print('{:<20}  {}'.format(name, fun(module)), flush=True)
    except ImportError:
      print(name, flush=True)

  import os
  name = os.uname()
  print('os: release', name.release, '  version: ', name.version, flush=True)

  from subprocess import call
  #with open('/usr/local/cuda/version.txt') as foo:
  #    print(foo.read())


  #assert platform.python_version() == CO_PYTHON, (
  #  CO_PYTHON, platform.python_version())
  #assert tf.__version__ == CO_TENSORFLOW, (CO_TENSORFLOW, tf.__version__)
  #assert keras.__version__ == CO_KERAS, (CO_KERAS, keras.__version__)


if __name__ == '__main__':
  main()
