## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
For probes, get base, attacks, positions by class for rep and max valid bases.

Reads probe metadata file, from main_quantify, and uses attack store api.
Which uses a dir for each separate batch/range of attack bases.

Returns pandas.DataFrame with fields:
 - trueLab: class of base image
 - bases: num base images used for attack trials (and correctly labeled)
 - attacks: num bases found with at least one attack
 - positions: num unique attack images, all positions attack found at
"""

import os
import re
from typing import List

import numpy as np
import pandas as pd

from config import RESULTS_BASE
import attack.config as cnf
from attack.store_attack import _LOG_IMAGE_RE  # to parse old logfile
import attack.store_attack

LOG_FILE = 'attack_log.txt'  # to parse old logfile


DEBUG = False
MAX_BASES = 5000

ATTACK_BASE = os.path.join(RESULTS_BASE, 'attack_t')  # attack run dirs parent

_META_FILE = 'probe_meta.txt'

class ProbeStore(object):
  """Access to probing attempts."""

  def __init__(self, store_base: str):
    self._store_base = store_base # top level directory where we store our data
    if DEBUG:
      print('\nProbe Store: ', os.path.realpath(store_base))

  def _file_paths(self, rep: int, file_name) -> List:
    """Return paths to filenames in each of reps subdirs."""
    sub_dirs = sorted([entry.name for entry in os.scandir(self._store_base)
                       if entry.is_dir()])
    rep_dirs = (dir_match.group(0)
                for dir_match in map(cnf._REPS_DIR_RE.search, sub_dirs)
                if dir_match and int(dir_match.group(4)) == rep)
    paths = [os.path.join(self._store_base, rep_dir, file_name)
             for rep_dir in rep_dirs]
    return paths

  def get_meta(self, rep: int) -> pd.DataFrame:
    """Return probe metadata, indexed on base image id.

    Fields are: Index: id, Columns:
    """
    # DataFrame for each subdir's metafile
    metas = [pd.read_table(path, sep='\s+', comment='#',)
             for path in self._file_paths(rep, _META_FILE)]
    return pd.concat(metas).set_index('id')

  def log_to_meta(self, rep: int) -> None:
    """Create (new style) meta files from (existing) log files."""
    log_paths = self._file_paths(rep, LOG_FILE)
    for path in log_paths:
      # With trial lines from log file
      with open(path) as log_file:
        trial_lines = (trial for trial in map(_LOG_IMAGE_RE.search, log_file)
                       if trial)
        ids, trueLab, target = zip(*[
          (int(trial.group(1)), int(trial.group(2)), int(trial.group(3)))
          for trial in trial_lines])

      # Save DataFrame
      probe = pd.DataFrame({'id': ids, 'trueLab': trueLab, 'target': target})
      head, _ = os.path.split(path)
      with open(os.path.join(head, _META_FILE), 'w') as out_f:
        probe.to_string(out_f, index=False)
      #probe2 = pd.read_table(os.path.join(head, _META_FILE), sep='\s+',)
      #print(probe2)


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
                     log: bool=False) -> pd.DataFrame:
  """Return bases, attacks, positions by class for rep upto max_bases for rep.

  Returns: DataFrame: Index: trueLab, Columns: bases, attacks, positions.
  """
  # Probe metadata
  probe_store = ProbeStore(attack_base)
  probe_store.log_to_meta(rep)
  p_meta = probe_store.get_meta(rep)
  if DEBUG:
    print(p_meta, p_meta.dtypes)

  # Attack metadata
  attack_store = attack.store_attack.AttackStore(attack_base)
  a_meta = attack_store.get_meta(rep)
  if DEBUG:
    print(a_meta, a_meta.dtypes)

  # Counts
  attacks = a_meta.index.value_counts().to_frame(name='att_pos')
  p_meta['positions'] = attacks.reindex(p_meta.index, fill_value=0)

  # Limit to our max_bases
  p_meta = p_meta.iloc[:max_bases]

  #print('probes with attacks\n', p_meta, '\n',p_meta.dtypes, flush=True)
  #print('attack\n', a_meta, '\n',a_meta.dtypes, flush=True)

  # Per class stats
  gb = p_meta.groupby('trueLab')
  agg = (gb.positions.agg(['size', lambda x: x.nonzero()[0].size, 'sum'])
         .rename(columns={'size': 'bases',
                          '<lambda>': 'attacks',
                          'sum': 'positions'}))
  if DEBUG:
    print('\nAgg:\n{}\n{}'.format(agg.T, agg.dtypes))

  if log: # print stats for this rep
    bases = agg.bases.sum()
    succ = agg.attacks.sum()
    imgs = int(agg.positions.sum())
    print(
      #'size: {:2d}, conf: {:4.2f}, rep: {:1d} start: {:3d}  bases: {:2d} ->'
      ' attacks: {:2d}, pos: {:5d}'
      ' rate: {:4.2f}, avg of succ: {:4.0f}, '
      ''.format(
        #size, conf, rep, start, bases,
        succ, imgs,
        succ / bases if bases else 0, imgs / succ if succ else 0,
      ), flush=True)

  return agg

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
