## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Exercise the datasetbuilder.  Testing some augmentation ideas post dataset"""

import tensorflow as tf
from keras.preprocessing.image import ImageDataGenerator

from config import cfg
import data.builder
from data.util import img_to_str

NAME = 'mnist'
REPS = 5
BATCH_SZ = 32

def main(cfg):
  """Setup builder. Call others."""
  sess = tf.compat.v1.keras.backend.get_session()  # The one KERAS.fit uses !!!

  # Builder: Create, get data, set up repetitions
  builder = data.builder.DatasetBuilder(cfg)
  print(builder)

  #show_data(builder, sess)
  augment(builder, sess)

def augment(builder, sess):
  """How to augment data."""

  datagen = ImageDataGenerator(
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
  )

  # Raw array to feed
  train_np = builder.as_data()['train']

  # Augment one numpy array
  img0 = train_np.image[0]
  print(img_to_str(img0))
  aug0 = datagen.random_transform(img0)
  print(img_to_str(aug0))

  ###
  # Non-Augmented
  # Dataset
  train_dss = builder.as_dataset(rep=0, batch_size=BATCH_SZ)['train']
  # Iterator
  trn_iter = tf.compat.v1.data.make_initializable_iterator(train_dss)
  sess.run([trn_iter.initializer],
           feed_dict={train_dss.x_place: train_np.image,
                      train_dss.y_place: train_np.trueLab,
           })
  # Show some data
  print('Train images:')
  next_element = trn_iter.get_next()
  for i in range(2):
    print(img_to_str(sess.run(next_element)[0]))

  ###
  # Dummy augment
  # Dataset and 'augmented'
  train_dss = builder.as_dataset(rep=0, batch_size=BATCH_SZ)['train']
  print(train_dss)
  def null_op(x, y):
    print('type x', type(x), 'shape', x.shape,
          '\ntype y', type(y))
    return x, y
  train_aug_ds = train_dss.dataset.map(null_op)
  print(train_aug_ds)
  # Iterator
  trn_iter = tf.compat.v1.data.make_initializable_iterator(train_aug_ds)
  sess.run([trn_iter.initializer],
           feed_dict={train_dss.x_place: train_np.image,
                      train_dss.y_place: train_np.trueLab,
           })
  # Iterator: show some data
  print('Train images:')
  next_element = trn_iter.get_next()
  for i in range(2):
    print(img_to_str(sess.run(next_element)[0]))

  ###
  # Augmented
  # Dataset + augmented dataset
  print('===== Augmented')
  train_dss = builder.as_dataset('train')
  def aug_op(x, y):
    print('type x', type(x), 'shape', x.shape,
          '\ntype y', type(y))
    aug_x = datagen.random_transform(x)
    #print('type aug', type(aug_x))
    return x, y
  train_aug_ds = train_dss.dataset.map(aug_op)
  print('Augmented dataset', train_aug_ds)

  # Iterator
  trn_iter = tf.compat.v1.data.make_initializable_iterator(train_aug_ds)
  sess.run([trn_iter.initializer],
           feed_dict={train_dss.x_place: train_np['image'],
                      train_dss.y_place: train_np['label'],
           })
  # Iterator: show some data
  print('Train images:')
  next_element = trn_iter.get_next()
  for i in range(2):
    print(img_to_str(sess.run(next_element)[0]))


def show_data(builder, sess):
  """Show simple data consistency."""
  # Dataset: Show raw data shapes
  train = builder.as_dataset('train')
  valid = builder.as_dataset('validation')
  print('Dataset:\n{}'.format(train))

  # Repetitions: Show indexes differ
  for rep in range(REPS):
    print('Rep', rep)

    # Raw arrays: to feed
    data_np = builder.as_numpy(rep)

    # Raw arrays: Show, differing order but same matching of id to label
    print('train ids:   ',
          ' '.join(['{:2d}'.format(i) for i in data_np['train']['id'][:20]]))
    print('train labels:',
          ' '.join(['{:2d}'.format(i) for i in data_np['train']['label'][:20]]))

    print('valid ids:   ',
          ' '.join(['{:2d}'.format(i)
                    for i in data_np['validation']['id'][:20]]))
    print('valid labels:',
          ' '.join(['{:2d}'.format(i)
                    for i in data_np['validation']['label'][:20]]))

    # Iterators: init
    trn_iter = tf.compat.v1.data.make_initializable_iterator(train.dataset)
    val_iter = tf.compat.v1.data.make_initializable_iterator(valid.dataset)
    sess.run([trn_iter.initializer, val_iter.initializer],
             feed_dict={train.x_place: data_np['train']['image'],
                        train.y_place: data_np['train']['label'],
                        valid.x_place: data_np['validation']['image'],
                        valid.y_place: data_np['validation']['label'],
             })

    # Iterators: show some data, consistent with arrays
    print('Train labels:')
    next_element = trn_iter.get_next()
    for i in range(3):
      print('{0.shape} {0}'.format(sess.run(next_element)[1]))


  return

  # Prep datasets
  train_batches = ds_info.splits['train'].num_examples // BATCH_SZ
  train = ds_data['train'].batch(BATCH_SZ, drop_remainder=True).cache().repeat()

  test_batches = ds_info.splits['test'].num_examples // BATCH_SZ
  test = ds_data['test'].batch(BATCH_SZ, drop_remainder=True).cache().repeat()


  sess = tf.compat.v1.keras.backend.get_session()

  print('Dataset:')
  print(train)

  # Iterator
  print('Iterators')
  demo_iter = tf.compat.v1.data.make_initializable_iterator(train)
  sess.run(demo_iter.initializer)

  # Show labels
  print('Train label batches: shape, labels, first few images:')
  next_element = demo_iter.get_next()
  imgs_labs_list = [sess.run(next_element) for _ in range(2)]
  print('\n'.join(['{0.shape}, {0.dtype} '.format(i_l[0]) for i_l in imgs_labs_list]))
  print('\n'.join(['{0.shape}, {0.dtype} '.format(i_l[1]) for i_l in imgs_labs_list]))

  # Plot images
  for imgs_labs in imgs_labs_list:
    fig, axes = plt.subplots(1, 5)
    for i in range(5):
      axes[i].imshow(imgs_labs[0][i][..., 0], cmap=plt.get_cmap("gray"))


if __name__ == '__main__':
  main(cfg)
