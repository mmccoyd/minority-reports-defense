## Copyright (C) 2017, Xinyu Liu <xinyuliu@berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.
"""
Plot targeted attack accuracy for each label.
"""
import pickle
import matplotlib.pyplot as plt
import numpy as np

from data import NUM_LABELS

def plot_acc(attack_succ):
  """Plot 10x10 subplots to illustrate attack accuracy versus center paste size
     for each target label, true label pair. """
  fig, axes = plt.subplots(nrows=NUM_LABELS, ncols=NUM_LABELS,
                           figsize=(15, 15), sharex=True, sharey=True)
  # TODO: 1. split figure at columns True 4 and 5; 2. plot different attacks on the same figure.

  ##### set properties of figure and subplots. #####
  # set same axes for all subplots.
  plt.setp(axes, xticks=np.arange(4, 28, 4), yticks=[0, 0.5, 1])
  # set title for rows and columns.
  # https://stackoverflow.com/questions/25812255/row-and-column-headers-in-matplotlibs-subplots
  cols = ['True {}'.format(l) for l in range(NUM_LABELS)]
  rows = ['Target {}'.format(l) for l in range(NUM_LABELS)]
  for axis, col in zip(axes[0], cols):
    axis.set_title(col, fontsize=9)
  for axis, row in zip(axes[:, 0], rows):
    axis.set_ylabel(row, fontsize=9)
  # set a global title.
  fig.suptitle('Attack Success Rate vs Center Area Size for Target and True Labels',
               fontsize=12)

  ##### plot 10x10 subplots with empty plots at the diagonal. #####
  for target_label in range(NUM_LABELS):
    for true_label in range(NUM_LABELS):
      subplot = axes[target_label, true_label]
      if target_label != true_label:
        dic = attack_succ[target_label][true_label]
        sizes = list(dic.keys())
        accs = list(dic.values())
        subplot.plot(sizes, accs, 'ro')
  plt.show()

if __name__ == '__main__':
  with open('attack_succ.pkl', 'rb') as f:
    success_rate = pickle.load(f)

  plot_acc(success_rate)
