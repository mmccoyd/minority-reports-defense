## cross_test.py - Manual tests of cross entropy
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""For manual checks on cross entropy."""

import numpy as np

EPSILON = 1e-10  # use: taking log

def cross(distA, distB):
  """Find cross entropy between distributions."""

  distA = np.array(distA)
  distB = np.array(distB)

  comp1 = -1 * np.multiply(distA, np.log(distB.clip(EPSILON)))
  comp2 = -1 * np.multiply(distB, np.log(distA.clip(EPSILON)))
  print('{:7}  {:7}  {:7}  {:7}'.format('distA', 'distB', 'log B', 'log A'))
  for i in range(len(distA)):
    print('{:7.5f}  {:7.5f}  {:7.5f}  {:7.5f}'.format(
      distA[i], distB[i], comp1[i], comp2[i]))
  print('{:7}  {:7}  {:7.5f}  {:7.5f}'.format(
    '', '', comp1.sum(), comp2.sum()))
