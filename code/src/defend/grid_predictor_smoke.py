## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

import tensorflow as tf

from client_model.imagenette import stub
from defend import grid_predictor

INPUT_SIZE = 32
CHAN = 3
FEATURE_SHAPE = (INPUT_SIZE, INPUT_SIZE, 3)
PATCH_SIZE = 2
OCCLUDE_SIZE = 8
STRIDE = 2
NUM_LABELS = 10

def main():

  model = stub.Stub(INPUT_SIZE)

  grid_predict = grid_predictor.OccludeGridPredictor(
    model,
    FEATURE_SHAPE,
    PATCH_SIZE,
    OCCLUDE_SIZE,
    STRIDE,
    NUM_LABELS)
  tf.print(grid_predict)

  image = tf.random.uniform(FEATURE_SHAPE, minval=0, maxval=1)

  pred_grid = grid_predict.predict(image[tf.newaxis])

  print('shape', pred_grid.shape, type(pred_grid))


if __name__ == '__main__':
  main()
