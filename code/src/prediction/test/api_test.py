## Copyright (C) 2018, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Exercise the prediction API as a test.

Run from code/src so results in ../../results/foo.
"""

import data  # for Part
import prediction

STORE_BASE = '../../results/store_base'


def test_code():
  """
  Exercise access to existing prediction, not creation of it.
  """

  # Access to the data
  #  dataset = data.restore(STORE_BASE)
  # Check we have the right STORE_BASE
  #  name, num_labels = dataset.name, dataset.num_labels


  # Get access to the predictions
  pred_store = prediction.get_store(STORE_BASE)

  # Get the predictions
  all_pixel = pred_store.get_pred(0, data.Part.val1, all_pixel = True)
  print('all_pixels val1 pred shape', all_pixel.shape)

  grid = pred_store.get_pred(0, data.Part.val1, all_pixel = False)
  print('grid val1 pred shape', grid.shape)



if __name__ == '__main__':
  test_code()
