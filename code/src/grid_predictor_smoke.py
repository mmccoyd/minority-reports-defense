## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

import os
import datetime
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'  # 0-INFO, 1-WARN, 2-ERROR, 3-FATAL

import tensorflow as tf

from client_model.imagenette import stub
from defend import grid_predictor
import defend.lib

import data.builder_tfds
import train
from config import cfg

INPUT_SIZE = 32
FEATURE_SHAPE = (INPUT_SIZE, INPUT_SIZE, 3)
PATCH_SIZE = 2
STRIDE = 2
VERBOSE_TRAIN = 2 # 0: none,  2: time (slows), results,  1: 2 + batches progress

BATCH_SZ = 32
rep = 1
epochs = 8

FAKE_IMAGES = 50

# Log root for debugger and subdirs for specific runs
LOG_DIR = '/tmp/logs/fit/'
LOG_DIR_SERIES = os.path.join(LOG_DIR,
                              datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
# Tensorboard callback
tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=LOG_DIR_SERIES,
                                                      histogram_freq=1,
                                                      profile_batch = '2, 200')

loss_object = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False)

@tf.function
def predict(client_model):
  grid_predict = grid_predictor.OccludeGridPredictor(
    client_model,
    PATCH_SIZE,
    STRIDE)
  tf.print(grid_predict)




  image = tf.random.uniform((FAKE_IMAGES,) + FEATURE_SHAPE, minval=0, maxval=1)

  pred_grid = grid_predict.predict_batch(image)

  print('shape', pred_grid.shape, type(pred_grid))



def main():
  # Data
  builder = data.builder_tfds.DatasetBuilder('imagenette', INPUT_SIZE, cfg)
  splits = builder.info.splits

  # Client Model
  client_model = stub.Stub(INPUT_SIZE)
  preproc = client_model.mr_expected_data_preprocess()
  optimizer=client_model.mr_suggested_optimizer(builder.num_batches(BATCH_SZ))

  # Trainer
  trainer = train.TrainerModel(FEATURE_SHAPE, client_model,
                               defend.lib.occlude_size(PATCH_SIZE, STRIDE))
  trainer.compile(optimizer=optimizer, loss=loss_object, metrics=['accuracy'])

  # Train
  data_sets = builder.as_dataset(rep=rep, batch_size=BATCH_SZ,
                                 preproc=preproc)
  trainer.fit(
    data_sets['train'].repeat(),
    steps_per_epoch=splits['train'].num_examples // BATCH_SZ,
    epochs=epochs,
    validation_data=data_sets['validation'],
    validation_steps=splits['validation'].num_examples // BATCH_SZ,
    callbacks=[tensorboard_callback],
    verbose=VERBOSE_TRAIN,
    )

  # Defend
  #predict(client_model)


if __name__ == '__main__':
  main()
