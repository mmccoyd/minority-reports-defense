## main_gridpredict.py - Test grid prediction results .npz file
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Load prediction file and print sample data as sanity check
"""

import numpy as np

PRED_FILE = "../results/predicts/grids.npz"

def main() -> None:
  """Load .npz file and print some of data."""

  # Load prediction file
  z_data = np.load(PRED_FILE)

  # Get config data
  conf = z_data['config'][0].view(np.recarray)
  print(conf.dtype.names)
  print(conf)
  print(conf.repeats)

  # Print true labels
  print('true')
  print(z_data['true0'][0:4])

  # Print int predictions
  print('As ints')
  pg_int = z_data['grid0'].argmax(axis=3).astype(np.uint8)
  print(pg_int[0])
  print(pg_int[1])
  print(pg_int[2])
  print(pg_int[3])

  # Print softmax predictions
  print('grid sample', '\n',
        z_data['grid0'][0, 0, 0], '\n',
        z_data['grid0'][1, 0, 0], '\n',
        z_data['grid0'][2, 0, 0], '\n',
        z_data['grid0'][3, 0, 0], '\n',
  )




if __name__ == '__main__':
  main()
