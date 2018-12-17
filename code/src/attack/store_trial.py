## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Get bases, attacks, positions by class for rep and max valid bases from logs.

Reads attack log and meta data files from main_quantify.
Which uses a dir for each separate batch/range of attack bases.

Returns pandas.DataFrame with fields:
 - trueLab: class of base image
 - bases: num base images used for attack trials (and correctly labeled)
 - attacks: num bases found with at least one attack
 - positions: num unique attack images, all positions attack found at
"""

import os
import re
import numpy as np
import pandas as pd

from config import RESULTS_BASE
from attack.store_attack import ATTACK_COLS, _REPS_DIR_RE, _LOG_IMAGE_RE

MAX_BASES = 100

LOG_FILE = 'attack_log.txt'  # Gives image ids tried
META_FILE = 'attack_meta'  # Gives success positions
ATTACK_BASE = os.path.join(RESULTS_BASE, 'attack_t')  # attack run dirs parent

# If we have matplotlib, define a plot function
try: # import plot_model if not on server
  import matplotlib.pyplot as plt
  from matplotlib import scale as mscale
  from matplotlib import transforms as mtransforms

  class ClassScale(mscale.ScaleBase):
    """Spreads out classes by their frequency in the data.

    Data ranges from 0 to NUM_CLASSES
    https://matplotlib.org/gallery/scales/custom_scale.html
    """
    name = 'classscale'

    def __init__(self, axis, *, mapping=None, **dwargs):
      mscale.ScaleBase.__init__(self)

    class Trasform(mtransforms.Transform):
      input_dims = 1
      output_dims = 1
      is_separable = True
      has_inverse = True

      def __init__(self, thresh):
        mtransforms.Transform.__init__(self)
        self.thresh = thresh

  def plot(total):
    """Plot attack success by base class, expand base scale by class freq."""
    axi = plt.gca()
    max_bases = total.bases.max()
    col = 0
    for cls, bases, attacks, positions, rate in total.itertuples():
      width = bases/max_bases
      axi.add_patch(plt.Rectangle([col, rate], width, 1))
      col += width
    axi.set_xlabel("Base class expanded by frequency")
    axi.set_ylabel("Attack success percent")
    axi.set_xticklabels([])
    axi.set_xticks([])

    plt.autoscale()
    fig = axi.get_figure()
    fig.savefig(os.path.join(ATTACK_BASE, 'bar.png'))

except ImportError: # otherwise define as no-op
  def plot(*args, **kwargs):
    pass


def get_attack_stats(attack_base: str, rep: int, max_bases: int=MAX_BASES,
                     log: bool=False):
  """Return bases, attacks, positions by class for rep to max base images."""
  # Subdir matches, filtered to this repetition
  dir_names = sorted([entry.name for entry in os.scandir(attack_base)
                      if entry.is_dir()])
  dir_matches = [dir_match for dir_match in map(_REPS_DIR_RE.search, dir_names)
                 if int(dir_match.group(4)) == rep]

  # Collect by class stats from sub dirs
  total = pd.DataFrame(columns=['bases', 'attacks', 'positions'], dtype='int')
  for dir_match in dir_matches:
    # Meta data for repetition batch
    size, conf, dir_rep, start, name = (
      int(dir_match.group(1)), float(dir_match.group(2)),
      int(dir_match.group(4)), int(dir_match.group(5)),
      dir_match.group(0))

    # Trial ids and trueLabels, from log file lines
    with open(os.path.join(ATTACK_BASE, name, LOG_FILE)) as log_file:
      trial_lines = (trial for trial in map(_LOG_IMAGE_RE.search, log_file)
                     if trial)
      ids, trueLabs = zip(*[(int(trial.group(1)), int(trial.group(2)))
                            for trial in trial_lines])
    trials = pd.DataFrame({'trueLab' : trueLabs}, index=ids)
    #print('trials\n', trials, '\n', trials.dtypes, flush=True)

    # Attack number of positons, from meta data and position counts
    att_fields = np.loadtxt(os.path.join(ATTACK_BASE, name, META_FILE),
                             dtype=ATTACK_COLS, ndmin=2, skiprows=2)
    att_bases  = pd.DataFrame({'id' : att_fields['id'][:, 0]})
    attacks = att_bases.id.value_counts().to_frame(name='att_pos')
    trials['positions'] = attacks.reindex(trials.index, fill_value=0)

    # Limit to our max_bases
    trials = trials.iloc[:max_bases]
    max_bases -= trials.shape[0]

    #print('trials with attacks\n', trials, '\n',trials.dtypes, flush=True)
    #print('attack\n', attacks, '\n',attacks.dtypes, flush=True)

    # Per class stats
    gb = trials.groupby('trueLab')
    agg = (gb.positions.agg(['size', lambda x: x.nonzero()[0].size, 'sum'])
           .rename(columns={'size': 'bases',
                            '<lambda>': 'attacks',
                            'sum': 'positions'}))
    #print('\nAgg:\n{}\n{}'.format(agg.T, agg.dtypes))

    # Update total
    total = total.add(agg, fill_value=0).astype('int')

    if log: # print stats of this dir log
      bases = agg.bases.sum()
      succ = agg.attacks.sum()
      imgs = int(agg.positions.sum())
      print(
        'size: {:2d}, conf: {:4.2f}, rep: {:1d} start: {:3d}  bases: {:2d} ->'
        ' attacks: {:2d}, pos: {:5d}'
        ' rate: {:4.2f}, avg of succ: {:4.0f}, '
        ''.format(
          size, conf, rep, start, bases,
          succ, imgs,
          succ / bases if bases else 0, imgs / succ if succ else 0,
        ), flush=True)

    if max_bases <= 0:
      break

  return total



def main(_args):
  """Run for several reps and print summary by class stats."""
  total = pd.DataFrame(columns=['bases', 'attacks', 'positions'])
  for rep in range(3):
    rep_tot = get_attack_stats(ATTACK_BASE, rep, MAX_BASES, log=True)

    # Print rep stats
    print('\nTotal: \n{}'.format(rep_tot.T))
    sums = rep_tot.sum()
    print(
      'Rep {} first {} bases:\n '
      '  attack success rate: {:5.1f}%, avg pos/success: {:4.0f}\n'.format(
        rep, sums.bases,
        sums.attacks / sums.bases * 100,
        sums.positions / sums.attacks),
      flush=True)

    # Add to by class sums
    total = total.add(rep_tot, fill_value=0).astype('int')


  # Print by class rates
  total = total.assign(
    rate = lambda x: (x['attacks'] / x['bases'] * 100).astype('int'))
  print('Total\n{}'.format(total.T))#, '\n', total.dtypes)


  plot(total)

  # axi = total[['rate', 'bases']].plot()#secondary_y=('bases'))
  # fig = axi.get_figure()
  # fig.savefig(os.path.join(ATTACK_BASE, 'fig.png'))


if __name__ == '__main__':
  main(0)
