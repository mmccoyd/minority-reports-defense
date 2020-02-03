## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

import pandas as pd
import tensorflow as tf
import tensorflow.keras.layers as tf_layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator

import data.util as util
from data.util import dataset_details
from model.model_mnist import DeotteConvPool, DeotteConvPoolSparse

from config import cfg

import data.mybuilder2 as mybuilder2
import data.mybuildersave as mybuildersave
import data.mybuildersparse as mybuildersparse


BATCH_SZ = 16



def make_model(input_shape):
  """Return new compiled model."""

  model = tf.keras.models.Sequential([
      # TF2 MNIST www.tensorflow.org/alpha/tutorials/images/intro_to_cnns
      tf_layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
      tf_layers.MaxPooling2D((2, 2)),
      tf_layers.Conv2D(64, (3, 3), activation='relu'),
      tf_layers.MaxPooling2D((2, 2)),
      tf_layers.Conv2D(64, (3, 3), activation='relu'),
      tf_layers.Flatten(),
      tf_layers.Dense(64, activation='relu'),
      tf_layers.Dense(10, activation='softmax')])

  model = DeotteConvPoolSparse()
  model.compile(optimizer='adam',
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy'])
  return model

def print_img(img, lab, show_rows: int = 24, show_cols: int = 24):
  """Print image stats and some data."""
  print('Shape', img.shape)
  print("Label", lab)

  print("Top left of image data:")
  print(pd.DataFrame(img[:show_rows, :show_cols, 0]))


def test_builder(sess, builder):
  # Builder: setup
  #print(builder)
  #builder.download_and_prepare()
  #print(builder)
  #builder.random_reps(2)
  print(builder)

  # Datasets: test
  dataset_details(builder.as_dataset(batch_size=1)['train'], sess)
  print('\n')
  dataset_details(builder.as_dataset(batch_size=2)['train'], sess)
  print('\n')
  dataset_details(builder.as_dataset(batch_size=2, augment=False)['train'],
                  sess)
  print('\n')

def test_builder_sparse(sess):
  # BuilderSparse: create and setup
  builder = mybuildersparse.DatasetBuilderSparse('mnist')
  print(builder)
  #builder.download_and_prepare()
  print(builder)
  #builder.random_reps(2)
  print(builder)

  dataset_details(builder.as_dataset(batch_size=1)['train'], sess)
  dataset_details(builder.as_dataset(batch_size=3)['train'], sess)
  dataset_details(builder.as_dataset(batch_size=3, train_rand=False)['train'],
                  sess)

  # Get some (img, spa), labs
  train_ds = builder.as_dataset(batch_size=20)['train']
  iter = tf.compat.v1.data.make_initializable_iterator(train_ds)
  sess.run(iter.initializer)
  next_element = iter.get_next()
  (imgs, spas), labs = sess.run(next_element)

  for i in range(2):
    print_img(imgs[i], labs[i])
    print_img(spas[i], labs[i])



def main():

  builder = mybuildersparse.DatasetBuilderSparse('mnist', reps=5)
  print(builder)

  return

  sess = tf.compat.v1.keras.backend.get_session()

  print(mybuildersave.DatasetBuilderSave(
    name=cfg.dataset, save_dir=cfg.data_savedir))

  print(mybuildersave.DatasetBuilderSave(
    name=cfg.dataset, save_dir=cfg.data_savedir))

  print(mybuildersave.DatasetBuilderSave(
    name=cfg.dataset, save_dir=cfg.data_savedir_lnk))

  #test_builder(sess, mybuilderstore.DatasetBuilderSaves(
  #  name=cfg.dataset, save_dir=cfg.data_savedir))
  test_builder_sparse(sess)

  return




  # Batch info

  # Prep datasets
  ds_data = builder.as_dataset(rep=0, batch_size=BATCH_SZ)
  train_batches = builder.info.splits['train'].num_examples // BATCH_SZ
  train = ds_data['train'].repeat()
  test_batches = builder.info.splits['validation'].num_examples // BATCH_SZ
  test = ds_data['validation'].cache().repeat()

  # Train
  EPOCHS = 2

  # Iterator
  train_iter = tf.compat.v1.data.make_initializable_iterator(train)
  test_iter = tf.compat.v1.data.make_initializable_iterator(test)
  sess.run([train_iter.initializer, test_iter.initializer])

  model = make_model(builder.info.features['image'].shape)

  # Train
  fit_hist = model.fit(train_iter,
                       steps_per_epoch=train_batches,
                       epochs=EPOCHS,

                       validation_data=test_iter,
                       validation_steps=test_batches,
                       )


if __name__ == '__main__':
  main()
