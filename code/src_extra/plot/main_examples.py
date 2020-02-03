## Copyright (C) 2018, Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENSE file in the root code directory.

"""
Show some example images for various metric values.
"""

import argparse
from collections import defaultdict
import os
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib import scale as mscale
from matplotlib import transforms as mtransforms


from config import RESULTS_BASE
import data.util

import metrics
import attack.store_trial

DEFAULT_STORE_BASE = os.path.join(RESULTS_BASE, 'store_base')
EXAMPLE_DIR = os.path.join(RESULTS_BASE, 'examples')

FILE_TMP = '{met:}_{name:}'
REP = 0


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
  """Plot benign false pos rate by class, expand class scale by class freq."""
  plt.rcParams.update({'font.size': 18})
  axi = plt.gca()
  max_cnt = total.cnt.max()
  col = 0
  for ind, cls, cnt, false_pos in total.itertuples():
    width = cnt/max_cnt
    rate = false_pos / cnt
    print(cls, rate, width)
    axi.add_patch(plt.Rectangle([col, rate], width, .01))
    col += width
  axi.set_xlabel("True label expanded by frequency")
  axi.set_ylabel("False positive rate")
  axi.set_xticklabels([])
  axi.set_xticks([])

  plt.autoscale()
  fig = axi.get_figure()
  fig.savefig(os.path.join(DEFAULT_STORE_BASE, 'false_pos.png'))


def main(args):
  """Save to disk some example images."""

  os.makedirs(EXAMPLE_DIR, exist_ok=True)

  # Metrics stores and metrics
  benign_store = metrics.get_store(args.store_base)
  benign, names = benign_store.read_metrics(REP)
  unan = benign[:, 3]

  # Debug
  print('metrics shape', benign.shape)
  print(names)
  print(benign[:10, 3])

  # Data store
  dataset = data.restore_store(args.store_base)
  gen_fact = dataset.load_gen_factory(REP)
  valid = gen_fact.get_data(gen_fact.slice_valid)

  # Examples
  if False:
    for i in range(100):
      met = unan[i]
      name = valid[i].name
      file_name = FILE_TMP.format(met=met, name=name)
      print(i, met, name)
      data.util.save_png_color(valid[i].image,
                               os.path.join(EXAMPLE_DIR, file_name))

  # Count how many false pos by class
  num_class = defaultdict(int)
  fal_pos = defaultdict(int)

  tab = pd.DataFrame({'trueLab' : valid.trueLab[:unan.size],
                      'unan' : unan})

  print('head', tab.head(30))
  print('shape', tab.shape)
  gb = tab.groupby('trueLab', )
  print(gb)

  for i in range(unan.size):
    trueLab = valid[i].trueLab
    met = unan[i]

    num_class[trueLab] += 1
    if met == 0:
      fal_pos[trueLab] += 1

  # Print false pos by class
  sum_cnt, sum_fpt = 0, 0
  for lab in range(43):
    cnt = num_class[lab]
    fpt = fal_pos[lab]

    print('{lab:2d} fpr:{fpr:4.2f}  cnt:{cnt:4d}  fpt:{fpt:4d}'.format(
      lab=lab, fpr=round(fpt/cnt, 2), cnt=cnt, fpt=fpt))

    sum_cnt += cnt
    sum_fpt += fpt

  print('fpr:{fpr:4.2f}  cnt:{cnt:4d}  fpt:{fpt:4d}'.format(
    fpr=round(sum_fpt/sum_cnt, 2), cnt=sum_cnt, fpt=sum_fpt))

  # Collect data need
  cnt = []
  pos = []
  for i in range(43):
    cnt.append(num_class[i])
    pos.append(fal_pos[i])

  # Put in data frame
  foo = pd.DataFrame({'trueLab' : range(43),
                      'cnt' : cnt,
                      'fal_pos' : pos})

  plot(foo)





def parse_args():
  """Parse arguments."""
  parser = argparse.ArgumentParser(add_help=True, description=__doc__)

  parser.add_argument(
    '-store_base', default=DEFAULT_STORE_BASE,
    help="Where to save experiment (models and datasets). "
         "(default: %(default)s)",
  )

  args = parser.parse_args()
  main(args)
  print('Done show examples.') # should go to console, regardless of logging.

if __name__ == '__main__':
  parse_args()
