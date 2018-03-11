## Copyright (C) 2018, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Exercise the prediction API as a test.

Run from code/src so results in ../../results/foo.
"""

import data
import prediction

MODEL_STORE = '../../results/model_store'


def test_code():
  """
  Exercise access to existing prediction, not creation of it.
  """
  # Get access to the data
  pred_store = prediction.get_store(MODEL_STORE)
#  dataset = data.restore(MODEL_STORE)

  # Check we have the right MODEL_STORE
#  name, num_labels = dataset.name, dataset.num_labels

  # Get the predictions
  all_pixel = pred_store.get_pred(1, data.Part.val1, all_pixel = True)
  print('all_pixels val1 pred shape', all_pixel.shape)

  grid = pred_store.get_pred(1, data.Part.val1, all_pixel = False)
  print('grid val1 pred shape', grid.shape)



if __name__ == '__main__':
  test_code()
