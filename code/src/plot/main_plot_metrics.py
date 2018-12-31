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
  from matplotlib.backends.backend_pdf import PdfPages
  MATPLOT = True
except ImportError:
  MATPLOT = False
  print('No matplotlib')

from config import RESULTS_BASE

import metrics

# Inputs
BENIGN = 'store_base'
ATTACK = 'store_base_attack'

# Outputs
BINS = 10
BLK = ' ▁▂▃▄▅▆▇█'  # unicode block elements, for console use
PLOTS = 'plots'  # where results go
PLOT_NAME = 'metrics.png'

TITLES = {'num_distinct_grid_predictions': 'Number of Labels Predicted in Grid',
          'second_greatest_full_softmax': 'Second Softmax',
          'search_attack_size3': 'Number of non Mode Predictions',
          'unanimous_vote': 'Unanimous Degrade Needed to Create Two Labels'}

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
  if met_name in ['num_distinct_grid_predictions',
                  'unanimous_vote']:
    edges = np.arange(0, int(max_) + 1, 1)

  # Find percent mass per bin
  frq = {}
  ret =  '    '
  ret += ' '.join(['{:6.1f}'.format(x) for x in edges]) + '\n'
  # Print as blocks and with values
  for nam, met in [('ben', benign_metric), ('att', attack_metric)]:
    freq, _ = np.histogram(met, bins=edges)
    frq[nam] = freq/len(met)
    print(nam, block_plot(frq[nam]))
    ret += nam + ' '
    ret += ' '.join([' {:5.1f}'.format(x * 100) for x in frq[nam]]) + '\n'

  if MATPLOT:
    plt.rcParams.update({'font.size': 18})

    # Plot metric
    width = 0.3 * (edges[1] - edges[0])
    plt.bar(edges[:-1], frq['ben'], width=width, align='edge', label='benign')
    plt.bar(edges[:-1] + width, frq['att'], width=width, align='edge',
            label='attack')

    # Setup plot
    plt.ylim(0, 1.0)

    # Add labels
    #plt.title(TITLES[met_name])
    #plt.text(max_/2, .9, met_name, horizontalalignment='center',)
    plt.legend()#(max_/2, .5))
    plt.ylabel('Proportion')
    plt.xlabel(TITLES[met_name])
    plt.legend(prop={'size': 10})

  return ret

def remove_axis_lines(axi):
  """Turn off axis ticks and lines."""
  axi.xaxis.set_major_locator(plt.NullLocator())
  axi.yaxis.set_major_locator(plt.NullLocator())
  for side in ['top', 'right', 'bottom', 'left']:
    axi.spines[side].set_visible(False)

def main(_args):
  """Create histograms of benign vs attack metrics."""

  rep = 0

  # Get metrics stores and metrics
  benign_store = metrics.get_store(os.path.join(RESULTS_BASE, BENIGN))
  benign, names = benign_store.read_metrics(rep)

  attack_store = metrics.get_store(os.path.join(RESULTS_BASE, ATTACK))
  attack, names2 = attack_store.read_metrics(rep)
  assert np.array_equal(names, names2)

  # Create plots dir
  os.makedirs(os.path.join(RESULTS_BASE, PLOTS), exist_ok=True)

  # Plot each metric
  for i, met_name in enumerate(names):
    ben = benign[:, i]
    att = attack[:, i]

    report_str = plot(ben, att, met_name)

    with PdfPages(
      os.path.join(RESULTS_BASE, PLOTS, met_name + '.pdf')) as pdf:

      # Save graph
      pdf.savefig(bbox_inches='tight', pad_inches=0, dpi=900)
      plt.clf()

      # Create log page, write log, save
      axi = plt.gca()
      remove_axis_lines(axi)
      plt.text(0, 1, report_str, family='monospace')
      pdf.savefig(bbox_inches='tight', pad_inches=0, dpi=900)
      plt.clf()


def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(add_help=True, description=__doc__)

  args = parser.parse_args()
  main(args)
  print('Done plot_cross.') # should go to console, regardless of logging.

if __name__ == '__main__':
  parse_args()
