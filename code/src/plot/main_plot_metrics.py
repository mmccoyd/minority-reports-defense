## Copyright (C) 2018, Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENSE file in the root code directory.

"""Plot metrics of benign v.s. attack sets."""

import argparse
import os.path

import numpy as np
try:
  import matplotlib.pyplot as plt
  MATPLOT = False
except ImportError:
  MATPLOT = False

import metrics

# Inputs
RESULTS_BASE = '../../results'
BENIGN = 'store_base'
ATTACK = 'store_base_attack'

# Outputs
BINS = 10
BLK = ' ▁▂▃▄▅▆▇█'  # unicode block elements, for console use
PLOTS = 'plots'  # where results go
PLOT_NAME = 'metrics.png'

def block_plot(proportions):
  """Turns iterable of [0.0, 1.0] into unicode block graph."""
  return ''.join([BLK[int(p * (len(BLK) - 1) + 0.5)] for p in proportions])

def plot(benign_metric, attack_metric, met_name):
  """Plot histogram of metric values for benign vs attack."""
  print(met_name)

  # Pick edges of bins
  min_ = min(np.amin(benign_metric), np.amin(attack_metric))
  max_ = max(np.amax(benign_metric), np.amax(attack_metric))
  edges = np.linspace(min_, max_, num=BINS+1)
  if met_name == 'num_distinct_grid_predictions':
    edges = np.arange(0, int(max_) + 1, 1)

  # Find percent mass per bin
  frq = {}
  for nam, met in [('ben', benign_metric), ('att', attack_metric)]:
    freq, _ = np.histogram(met, bins=edges)
    frq[nam] = freq/len(met)
    print(nam, block_plot(frq[nam]))

  if MATPLOT:

    # Plot metric
    width = 0.3 * (edges[1] - edges[0])
    plt.bar(edges[:-1], frq['ben'], width=width, align='edge', label='benign')
    plt.bar(edges[:-1] + width, frq['att'], width=width, align='edge',
            label='attack')

    # Setup plot
    #plt.yscale('log')
    plt.ylim(0, 1.0)

    # Add labels
    plt.title(met_name)
    #plt.text(max_/2, .9, met_name, horizontalalignment='center',)
    plt.legend()#(max_/2, .5))
    plt.ylabel('Proportion')
    plt.legend(prop={'size': 10})

def main(_args):
  """Create histograms of benign vs attack metrics."""
  rep = 0

  # Get metrics stores and metrics
  benign_store = metrics.get_store(os.path.join(RESULTS_BASE, BENIGN))
  benign, names = benign_store.read_metrics(rep)

  attack_store = metrics.get_store(os.path.join(RESULTS_BASE, ATTACK))
  attack, names2 = attack_store.read_metrics(rep)
  assert np.array_equal(names, names2)

  # Plot each metric
  for i, met_name in enumerate(names):
    ben = benign[:, i]
    att = attack[:, i]

    if MATPLOT:
      plt.subplot(2, 2, i + 1)
    plot(ben, att, met_name)

  if MATPLOT:
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_BASE, PLOTS, PLOT_NAME))
    plt.show()

def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(add_help=True, description=__doc__)

  args = parser.parse_args()
  main(args)
  print('Done plot_cross.') # should go to console, regardless of logging.

if __name__ == '__main__':
  parse_args()
