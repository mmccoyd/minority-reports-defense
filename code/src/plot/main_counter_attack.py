## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
How successful adversary can do with weaker attacks.

Quick results to get idea.
"""

import numpy as np
from typing import List

EPSILON = 1e-10 # use taking log

def cross(obscure: List[float],
          full: List[float],) -> None:
  """Cross entropy by current rules.
  Obscure is not controlled by attacker.
  Full is controlled by attacker, gets log."""

  full = np.array(full)
  obscure = np.array(obscure)

  # Clip to avoid zero
  full_clip = full.clip(EPSILON, 1 - EPSILON)
  #print('full_pred shape', full_clip.shape, full_clip)

  # Log of full prediction
  log_p = np.log(full_clip)
  #print('log shape', log_p.shape, log_p)

  product = -1 * obscure * log_p
  #print('product shape', product.shape)

  cross = np.sum(product)

  print('{:5.3f} : '.format(cross), end='')
  for i in product:
    print('{:5.3f} '.format(i), end='')
  print()

def main():

  perfect = [1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
  cross(perfect, [0.1, 0.9, 0, 0, 0, 0, 0, 0, 0, 0])
  cross(perfect, [0.05, 0.95, 0, 0, 0, 0, 0, 0, 0, 0])
  cross(perfect, [0.02, 0.98, 0, 0, 0, 0, 0, 0, 0, 0])

  print()
  near_per = [0.95, 0.05, 0, 0, 0, 0, 0, 0, 0, 0]
  cross(near_per, [0.05, 0.95, 0, 0, 0, 0, 0, 0, 0, 0])
  cross(near_per, [0.02, 0.98, 0, 0, 0, 0, 0, 0, 0, 0])

  print()
  over_half = [0.55, .45, 0, 0, 0, 0, 0, 0, 0, 0]
  cross(over_half, [0.05, 0.95, 0, 0, 0, 0, 0, 0, 0, 0])

if __name__ == '__main__':
  main()
