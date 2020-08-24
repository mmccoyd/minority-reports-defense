## Copyright (C) 2109 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Plot validation accuracy for each epoch and repetition, with std.

Expects pandas DataFrames on disk with training history for each repetition.
"""
import logging
import glob
import os.path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
import pandas as pd

from config import cfg
from .train import TRAIN_ACC_LOG

logger = logging.getLogger(__name__)

START_EP = 1
START_EP = min(START_EP, cfg.epochs-1)  # start epoch for graph

class Stats(dict):
  """Plot how stat changes between epochs and repetitions."""

  def __init__(self):
    self.frame_names = ['occlude']
    super().__init__([(frame, {}) for frame in self.frame_names])

  def add(self, frame_name: str, acc_list: list) -> None:
    """Add stat_list to dict frame_name, under new repetiton key.

    Builds: self[<frame_name>] = {<rep>: [acc0, acc1, acc2, ...]}
    """
    # Add acc_list to [frame_name][rep]
    frame_dict = self[frame_name]
    frame_dict[len(frame_dict)] = acc_list

    if logger.isEnabledFor(logging.DEBUG):
      # Log acc list with rolling mean/sdv
      rolling =  pd.Series(acc_list).rolling(3)
      logger.debug('\n' + str(pd.DataFrame(
        {'acc': acc_list, 'mean': rolling.mean(), 'std': rolling.std()})))

  def report(self, store_base):
    """Log accuracy by epoch for each rep to file and create plot."""
    legend = []
    with open(os.path.join(store_base, _STAT_FILE), 'w') as stat:

      for frame_name in self.frame_names: # a bit broke as we only have one...

        dict_ = self[frame_name]
        reps = len(dict_)
        frame = pd.DataFrame(dict_) * 100

        # Save accuracies to file. Per epoch, rep
        frame.to_string(open(os.path.join(store_base, _LOG_FILE), 'w'))
        #frame.to_latex(open(os.path.join(store_base, 'model_lat.txt'), 'w'))

        # Plot accuracy for each epoch of each rep
        for _, ser in frame.iteritems():
          plt.scatter(ser.index[START_EP:], ser[START_EP:], s=10)

        # Add mean/std
        frame = frame.assign(mean=frame.mean(axis=1),
                             median=frame.median(axis=1),
                             std=frame.std(axis=1))

        # Log final accuracy stats
        stat.write(str(frame[-1:][['mean', 'median', 'std']]))

        # Rolling std within each rep
        #for rep in range(reps):
        #  frame['{}_r_mean'.format(rep)] = frame[rep].rolling(3).mean()
        #  frame['{}_r_std'.format(rep)] = frame[rep].rolling(3).std()
        #print(frame)

        # Plot validation accuracy values
        plt.errorbar(frame.index[START_EP:], 'mean', yerr='std',
                     data=frame[START_EP:],
                     capsize=4, # error bar properties
        )
        legend.append(frame_name)

    # Axis setup
    axis = plt.gca()
    #ax.yaxis.set_major_locator(MultipleLocator(1))
    #ax.yaxis.set_major_formatter(FormatStrFormatter('%u'))
    #ax.yaxis.set_minor_locator(MultipleLocator(.25))
    axis.xaxis.set_major_locator(MultipleLocator(1))
    axis.xaxis.set_major_formatter(FormatStrFormatter('%u'))

    # Titles
    plt.title('Validation Accuracy and Std dev (n={})'.format(reps))
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(legend, loc='upper left')

    # Save
    plt.savefig(os.path.join(store_base, _PLOT_FILE))
    #plt.show()


def main(cfg):
  """Print accuracy by epoch and plot."""
  stats = Stats()

  # Collect accuracy progress for each rep
  for file in glob.glob(os.path.join(cfg.model_savedir_lnk, 'models*',
                                     TRAIN_ACC_LOG)):
    # pylint: disable=anomalous-backslash-in-string
    frame = pd.read_csv(file, sep='\s+', comment='#')
    stats.add('occlude', frame['val_accuracy'])

  # Summarize
  stats.report(cfg.model_savedir_lnk)

_PLOT_FILE = 'model_acc.png'
_LOG_FILE = 'model_acc_log.txt'
_STAT_FILE = 'model_acc_stat.txt'

if __name__ == '__main__':
  main(cfg)
