## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Smoke test normal convolution, as template to smoke test sparse inv conv."""

import tensorflow as tf
import tensorflow.keras.layers as tf_layers
import tensorflow_datasets as tfds

BATCH_SZ = 32
EPOCHS = 2
NAME = 'mnist'

def make_model(input_shape):
  """Return new compiled model. A simple MNIST one."""
  # TF2 MNIST www.tensorflow.org/alpha/tutorials/images/intro_to_cnns

  place_image = tf_layers.Input(shape=input_shape, name='image',)

  f_ten = tf_layers.Conv2D(32, (3, 3),
                           activation='relu',
                           input_shape=input_shape)(place_image)
  f_ten = tf_layers.MaxPooling2D((2, 2))(f_ten)
  f_ten = tf_layers.Conv2D(64, (3, 3), activation='relu')(f_ten)
  f_ten = tf_layers.MaxPooling2D((2, 2))(f_ten)
  f_ten = tf_layers.Conv2D(64, (3, 3), activation='relu')(f_ten)
  f_ten = tf_layers.Flatten()(f_ten)
  f_ten = tf_layers.Dense(64, activation='relu')(f_ten)
  f_ten = tf_layers.Dense(10, activation='softmax')(f_ten)
  model = tf.keras.models.Model(inputs=place_image,
                                outputs=f_ten,
                                name='simp_model')

  model.compile(optimizer='adam',
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy'])
  return model

def main():
  sess = tf.keras.backend.get_session()

  # Datasets
  builder = tfds.builder(NAME)
  builder.download_and_prepare(download_dir='./tfds')
  ds_info = builder.info
  ds_data = builder.as_dataset(as_supervised=True) # Model.fit needs tuples
  # Train
  train_batches = ds_info.splits['train'].num_examples // BATCH_SZ
  train_ds = (ds_data['train']
              .batch(BATCH_SZ, drop_remainder=True)
              .cache().repeat())

  #train_ds = Zip(

  test_batches = ds_info.splits['test'].num_examples // BATCH_SZ
  test_ds = (ds_data['test']
             .batch(BATCH_SZ, drop_remainder=True)
             .cache().repeat())

  # Iterators
  train_iter = train_ds.make_initializable_iterator()
  test_iter = test_ds.make_initializable_iterator()
  sess.run([train_iter.initializer, test_iter.initializer])

  # Model
  shape = ds_info.features['image'].shape
  print(shape)
  model = make_model(shape)
  model.summary()

  # Train
  fit_hist = model.fit(train_iter,
                       steps_per_epoch=train_batches,
                       epochs=EPOCHS,

                       validation_data=test_iter,
                       validation_steps=test_batches,
                       )

if __name__ == '__main__':
  main()
