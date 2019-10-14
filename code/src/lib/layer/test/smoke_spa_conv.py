## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Smoke test normal convolution, as template to smoke test sparse inv conv."""

import re

import numpy as np
import tensorflow as tf
import tensorflow.keras.layers as tf_layers
import tensorflow_datasets as tfds
from tensorflow.data import Dataset

from lib.layer.eat import EatLayer
from lib.layer.spa_conv_v5 import SpaConv2D

DEBUG_WITH_EAT = False

NAME = 'mnist'
BATCH_SZ = 32
EPOCHS = 2

def show_shape(name, dataset, sess):
  """Show shapes DS produces."""
  print(name)

  print('  Shapes:',
    re.sub(r"TensorShape\(\[([^]]*)\]\)", r"Tens[\1]",
           re.sub(r"Dimension\((\d+)\)", r"\1",
                  str(dataset.output_shapes))))
  print('  Types', dataset.output_types)

def make_model(input_shape):
  """Return new compiled model. A simple MNIST one."""
  # TF2 MNIST www.tensorflow.org/alpha/tutorials/images/intro_to_cnns

  place_image = tf_layers.Input(shape=input_shape, name='image',)
  place_sparsity = tf_layers.Input(shape=input_shape[:2] + (1,),
                                   name='sparsity',)

  if DEBUG_WITH_EAT:
    f_ten = EatLayer(input_shape=(input_shape,
                                  input_shape[:2] + (1,))
                     )((place_image, place_sparsity))
    f_ten = tf_layers.Conv2D(32, (3, 3), activation='relu')(f_ten)
  else:
    f_ten, s_ten = SpaConv2D(32, (3, 3), activation='relu',
                             input_shape=(input_shape,
                                          input_shape[:2] + (1,))
                     )((place_image, place_sparsity))

  f_ten = tf_layers.MaxPooling2D((2, 2))(f_ten)
  f_ten = tf_layers.Conv2D(64, (3, 3), activation='relu')(f_ten)
  f_ten = tf_layers.MaxPooling2D((2, 2))(f_ten)
  f_ten = tf_layers.Conv2D(64, (3, 3), activation='relu')(f_ten)
  f_ten = tf_layers.Flatten()(f_ten)
  f_ten = tf_layers.Dense(64, activation='relu')(f_ten)
  f_ten = tf_layers.Dense(10, activation='softmax')(f_ten)

  model = tf.keras.models.Model(inputs=[place_image, place_sparsity],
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
  builder.download_and_prepare()
  ds_info = builder.info
  ds_data = builder.as_dataset(as_supervised=True) # Model.fit needs tuples
  shape = ds_info.features['image'].shape

  # Sparse (fake)
  ones = np.ones((1,) + shape[:-1] + (1,), dtype=np.float32)
  ones_ds = (Dataset.from_tensor_slices(ones)
             .repeat())
  show_shape('ones', ones_ds, sess)

  # Train
  train_batches = ds_info.splits['train'].num_examples // BATCH_SZ
  splice_sparse_in = lambda img_lab, sparse: ((img_lab[0], sparse), img_lab[1])
  train_ds = (Dataset.zip((ds_data['train'], ones_ds))
              .map(splice_sparse_in)
              .batch(BATCH_SZ, drop_remainder=True)
              .cache().repeat())
  show_shape('train', train_ds, sess)

  # Test
  test_batches = ds_info.splits['test'].num_examples // BATCH_SZ
  test_ds = (Dataset.zip((ds_data['test'], ones_ds))
             .map(splice_sparse_in)
             .batch(BATCH_SZ, drop_remainder=True)
             .cache().repeat())
  show_shape('test', test_ds, sess)

  # Iterators
  train_iter = train_ds.make_initializable_iterator()
  test_iter = test_ds.make_initializable_iterator()
  sess.run([train_iter.initializer, test_iter.initializer])

  # Model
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
