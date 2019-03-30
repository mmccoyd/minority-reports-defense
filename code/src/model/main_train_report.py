## Copyright (C) 2109 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Plot validation accuracy during training.

Expects pandas DataFrames on disk with training history for each repetition.
"""

import glob
import os.path

import matplotlib.pyplot as plt
import pandas as pd

from config import cfg

DEBUG = False

class Stats(dict):
  """Plot how stat changes between epochs and repetitions."""

  def __init__(self):
    self.models = ['occlude', 'all_pixel']
    for model in self.models:
      self[model] = {}

  def add(self, model: str, acc_list: list) -> None:
    """Add stat_list to dict model, under new repetiton key.

    Builds: self[<model>] = {<rep>: [s0, s1, s2, ...]}
    """
    # Add acc_list to [model][rep]
    model_dict = self[model]
    model_dict[len(model_dict)] = acc_list

    if DEBUG:
      # Print acc list with rolling mean/sdv
      series = pd.Series(acc_list)
      roll = series.rolling(3)
      print(pd.DataFrame({'acc': acc_list,
                          'mean': roll.mean(), 'std': roll.std()}))

  def report(self, store_base):
    legend = []
    for model in self.models:
      #print(model)
      reps = len(self[model])
      frame = pd.DataFrame(self[model])
      frame = frame.assign(mean=frame.mean(axis=1),
                           median=frame.median(axis=1),
                           std=frame.std(axis=1))
      for rep in range(reps):
        frame['{}_r_mean'.format(rep)] = frame[rep].rolling(3).mean()
        frame['{}_r_std'.format(rep)] = frame[rep].rolling(3).std()
      #print(frame)

      # Plot training & validation accuracy values
      plt.errorbar(frame.index[2:], 'mean', yerr='std', data=frame[2:],
                   capsize=4, # error bar properties
      )
      legend.append(model)

    plt.title('Model accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(legend, loc='upper left')
    plt.savefig(os.path.join(store_base, _PLOT_FILE))
    plt.show()


def run(cfg):
  stats = Stats()

  for model in ['all_pixel', 'occlude']:
    files = glob.glob(os.path.join(cfg.model_savedir_lnk, 'models*',
                                   'model_' + model + '.txt'))
    for file in files:
      frame = pd.read_table(file, sep='\s+', comment='#')
      series = frame['val_acc']
      stats.add(model, series)

  stats.report(cfg.model_savedir_lnk)


_PLOT_FILE = 'model_acc.png'


if __name__ == '__main__':
  run(cfg)
