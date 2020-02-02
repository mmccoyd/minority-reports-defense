## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Demo what the data we get is like.

"""
from pandas import DataFrame

from config import cfg
import data.main_data_prep

import data.set_mnist


# Use internal program to create data store

#data.main_data_prep.run(cfg)

# Get and show some data
(x_train_raw, y_train), (x_test_raw, y_test) = data.set_mnist.load_data()

# Show shapes
print('Raw train data:',
      '\n type:', type(x_train_raw),
      '\n shape:', x_train_raw.shape,
      flush=True)


# Show some image as data in picture
im_num = 10
SHOW_ROWS, SHOW_COLS = 15, 15
img_raw = x_train_raw[im_num]
print(DataFrame(img_raw[:SHOW_ROWS, :SHOW_COLS, 0]))
