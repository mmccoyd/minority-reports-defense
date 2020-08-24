## Copyright (C) 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Functions to show shape of dataset or builder likely better. """

import matplotlib.pyplot as plt
import tensorflow as tf

from . import util

def show_images_in_rows(sess, dataset,
                        rows=3, cols=5):
  """Show some images from dataset to verify using correct ones."""
  # Iter
  itr = tf.compat.v1.data.make_initializable_iterator(dataset)
  sess.run(itr.initializer)
  next_element = itr.get_next()
  # Display labels and images
  for _ in range(rows):
    (imgs, _sparse), labs = sess.run(next_element)
    print(labs[:cols])
    _fig, axes = plt.subplots(1, cols)
    for i in range(cols):
      axes[i].imshow(imgs[i][..., 0], cmap=plt.get_cmap("gray"))

def cardinality(dataset: tf.data.Dataset):
  """Return cardinality, if known. Wrapper around session using cardinality."""
  with tf.compat.v1.Session() as sess:
    return sess.run(tf.data.experimental.cardinality(dataset))

def dataset_details(dataset, sess, show_images=False):
  """Show details"""

  # Iters
  iter_ = tf.compat.v1.data.make_initializable_iterator(dataset)
  sess.run(iter_.initializer)

  print()
  next_element = iter_.get_next()
  imgs, labs = sess.run(next_element)
  print()


  # Show info
  print(
    'Dataset meta info: \n'
    '  Shapes: {}\n'
    '  Types: {}'.format(dataset.output_shapes, dataset.output_types))

  # See if includes sparse
  len_shape_0 = len(dataset.output_shapes[0])
  sparse = len_shape_0 == 2

  # Show labels, image
  next_element = iter_.get_next()
  if sparse: # Sparse
    imgs_spas, labs = sess.run(next_element)
    imgs, spas = imgs_spas
    print(
      'Iter returns tuple of (images, sparsity), labels)',
      '\n shapes: (({}, {}), {})'.format(imgs.shape, spas.shape, labs.shape),
      '\n dtypes: (({}, {}), {})'.format(imgs.dtype, spas.dtype, labs.dtype))

  else: # no sparse
    imgs, labs = sess.run(next_element)
    print('Iter returns tuple of (images, labels)',
          '\n  shapes: ({}, {})'.format(imgs.shape, labs.shape),
          '\n  dtypes: ({}, {})'.format(imgs.dtype, labs.dtype))

    if show_images:
      imgs_labs_list = [sess.run(next_element) for _ in range(1)]
      # Images
      for imgs_labs in imgs_labs_list:
        print(util.img_to_str(imgs_labs[0][0]))
        print('label', imgs_labs[1][0], '\n')
