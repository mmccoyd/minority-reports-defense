## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.


import tensorflow as tf
import tensorflow.keras.layers as tf_layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator

import data2.mybuilder2 as mybuilder2
import data2.mybuildersparse as mybuildersparse
import data.util as util
from model.model_mnist import DeotteConvPool, DeotteConvPoolSparse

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

def dataset_details(dataset, sess):
  """Show details"""
  # Iters
  iter = dataset.make_initializable_iterator()
  sess.run(iter.initializer)

  # Show info
  print(
    'Dataset meta info: \n'
    '  Shapes: {}\n'
    '  Types: {}\n'.format(dataset.output_shapes, dataset.output_types))

  # See if includes sparse
  len_shape_0 = len(dataset.output_shapes[0])
  sparse = len_shape_0 == 2

  # Show labels, image
  next_element = iter.get_next()
  if sparse: # Sparse
    imgs_spas, labs = sess.run(next_element)
    imgs, spas = imgs_spas
    print(
      '\nIter returns tuple of (images, sparsity), labels)',
      '\n shapes: (({}, {}), {})'.format(imgs.shape, spas.shape, labs.shape),
      '\n dtypes: (({}, {}), {})'.format(imgs.dtype, spas.dtype, labs.dtype))

  else: # no sparse
    imgs, labs = sess.run(next_element)
    print('\nIter returns tuple of (images, labels)',
          '\n  shapes: ({}, {})'.format(imgs.shape, labs.shape),
          '\n  dtypes: ({}, {})'.format(imgs.dtype, labs.dtype))

    imgs_labs_list = [sess.run(next_element) for _ in range(1)]
    # Images
    for imgs_labs in imgs_labs_list:
      print(util.img_to_str(imgs_labs[0][0]))
      print('label', imgs_labs[1][0], '\n')


def main():

  # Builder: create and setup
  builder = mybuilder2.DatasetBuilder('mnist')
  print(builder)
  builder.download_and_prepare()
  print(builder)
  builder.random_reps(2)
  print(builder)

  sess = tf.keras.backend.get_session()

  # Datasets: test
  if True:
    dataset_details(builder.as_dataset(batch_size=1)['train'], sess)
    dataset_details(builder.as_dataset(batch_size=2)['train'], sess)
    dataset_details(builder.as_dataset(batch_size=2, augment=False)['train'],
                    sess)


  # BuilderSparse: create and setup
  builder = mybuildersparse.DatasetBuilderSparse('mnist')
  print(builder)
  builder.download_and_prepare()
  print(builder)
  builder.random_reps(2)
  print(builder)

  dataset_details(builder.as_dataset(batch_size=3)['train'], sess)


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
  train_iter = train.make_initializable_iterator()
  test_iter = test.make_initializable_iterator()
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
