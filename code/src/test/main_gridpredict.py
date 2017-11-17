## main_gridpredict.py - Test grid prediction results .npz file
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Load prediction file and print accuracy and sample data as sanity check.
"""

import numpy as np

PRED_FILE = "../results/predicts/grids.npz"

def main() -> None:
  """Load .npz file and print some of data."""

  # Load prediction file
  z_data = np.load(PRED_FILE)

  # Get config data
  config = z_data['config'][0].view(np.recarray)
  print('Config values')
  print(config.dtype.names)
  print(config)

  for rep in range(config.repeats):
    # Read true labels
    true_label_int = z_data['true{rep}'.format(rep=rep)]
    assert len(true_label_int.shape) == 1, true_label_int.shape

    # Read full net predicts, convert to labels
    full_net_soft = z_data['full_net{rep}'.format(rep=rep)]
    full_net_int = full_net_soft.argmax(axis=1)
    assert len(full_net_int.shape) == 1,  full_net_int.shape

    # Print accuracy
    accuracy = np.mean(true_label_int == full_net_int)
    print('repeat{} accuracy'.format(rep), accuracy)


  # Print int predictions
  print('First few of repeat 0 argmax of each obscure location')
  pg_int = z_data['grid0'].argmax(axis=3).astype(np.uint8)
  print(pg_int[0])
  print(pg_int[1])
  print(pg_int[2])
  print(pg_int[3])

  # Print softmax predictions
  print('First few of repeat 0 obscure grid 0,0 as softmax', '\n',
        z_data['grid0'][0, 0, 0], '\n',
        z_data['grid0'][1, 0, 0], '\n',
        z_data['grid0'][2, 0, 0], '\n',
        z_data['grid0'][3, 0, 0], '\n',
  )

if __name__ == '__main__':
  main()
