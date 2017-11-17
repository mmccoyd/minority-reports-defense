## plot_cross.py - Plot histogram of cross entropies
##
## Copyright (C) 2017, Won Park <wonpark@berkeley.edu>,
##                     Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENSE file in the root code directory.

"""Plot cross entropy within validation set vs within attack set."""

import argparse
import os.path

import numpy as np
import matplotlib.pyplot as plt

from config import DEFAULT_GRIDSBASE
from config import DEFAULT_CROSS_VALIDATION, DEFAULT_CROSS_ATTACK


def calc_max_cross_entropy(grid, perc):
  """
  Ouputs the n-th percentile cross entropy value across the max of all images
  Input: A cross entropy grid
  Output: A list of max cross entropies
          The perc-th percentile
  """
  #Collect list of max cross_entropy per image
  max_entropies = []

  for image in grid:
    max_entropy_val = np.amax(np.array(image))
    max_entropies.append(max_entropy_val)

  return max_entropies, np.percentile(max_entropies, perc)

DATA = 'cross_full'

CLIP_MAX = 10
EDGES = 20

def main(_args):
  """Create histogram of validation vs attack cross entropies."""

  z_data = np.load(os.path.join(DEFAULT_GRIDSBASE, DEFAULT_CROSS_VALIDATION))
  #config.repeats = z_data['config'][0].view(np.recarray)

  edges = np.linspace(0, CLIP_MAX, num=EDGES)
  print('edges', edges)

  series = {}
  for rep in [0]:#range(3): #config.repeats):
    print('rep', rep)
    cross = z_data[DATA + '{}'.format(rep)]

    # Find max cross entropy for each image

    # max cross per image
    maxes = np.amax(cross, axis=(1, 2))

    maxes = np.clip(maxes, 0, CLIP_MAX)  # hack

    # counts, then percent mass per bin
    frq, edges = np.histogram(maxes, bins=edges)
    print(frq)
    frq = frq/len(cross)
    print(frq)

    # Save
    series[rep] = frq * 100

  # Attacks
  cross_data = np.load(os.path.join(DEFAULT_GRIDSBASE, DEFAULT_CROSS_ATTACK))
  print(cross_data)
  print(cross_data.files)
  cross = cross_data[DATA + '0']
  maxes = np.amax(cross, axis=(1, 2))
  maxes = np.clip(maxes, 0, CLIP_MAX)  # hack
  frq, edges = np.histogram(maxes, bins=edges)
  #print('attack maxes', frq)
  frq = frq/len(cross)
  attacks = frq * 100

  # Plot
  #colors = ['red']#, 'tan', 'lime']
  #crosses = [series[0]]#, series[1], series[2]]
  width = 0.2 * (edges[1] - edges[0])

  plt.bar(edges[:-1], series[0], width=width, align='edge')
  #plt.bar(edges[:-1] + width, series[1], width=width, align='edge')
  #plt.bar(edges[:-1] + 2 * width, series[2], width=width, align='edge')
  plt.bar(edges[:-1] + 3 * width, attacks, width=width, align='edge')


  plt.yscale('log')
  plt.title('Max cross entropy distributions for validation and attack sets.')
  plt.ylabel('Percent of Dataset')
  plt.xlabel('Image Max Cross Entropy')
  #plt.legend(['Validation 0', 'Validation 1', 'Validation 2', 'Attack'])
  plt.legend(['Validation 0', 'Attack'])
  plt.legend(prop={'size': 10})
  # plt.save('foo.png')
  plt.show()


def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(add_help=True, description=__doc__)

  parser.add_argument(
    '-perc', type=float, default=99.99,
    help="Percentile.",
  )

  args = parser.parse_args()
  main(args)
  print('Done plot_cross.') # should go to console, regardless of logging.

if __name__ == '__main__':
  parse_args()
