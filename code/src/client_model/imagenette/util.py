## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

from tensorflow.keras import layers, initializers

from client_model import SpaConv2D

# Filter sizes of convolutions
FILT1 = 64
FILT2 = 128
FILT3 = 256
FILT4 = 512
FILT5 = 512

def make_sub(f_ten, s_ten, layerset, layers_num, filters):
  """VGG-16-BN PyTorch pretrained layer style."""
  for num in range(1, layers_num+1):
    f_ten, s_ten = SpaConv2D(
      filters, (3, 3),
      padding='same',
      use_bias=False,      #  PyTorch does true, despite BN next.
      name=f'Conv-{layerset}-{num}')([f_ten, s_ten])
    f_ten = layers.BatchNormalization(name=f'Bn-{layerset}-{num}')(f_ten)

    # Activation
    #f_ten = layers.Activation('relu', name=f'Ac-{layerset}-{num}')(f_ten)
    #f_ten = layers.LeakyReLU(name=f'Ac-{layerset}-{num}')(f_ten)
    f_ten = layers.PReLU(alpha_initializer=initializers.Constant(0.25),
                         name=f'Ac-{layerset}-{num}')(f_ten)
    #f_ten = layers.Activation('swish', name=f'Ac-{layerset}-{num}')(f_ten)

  # Pooling
  f_ten = layers.MaxPooling2D(pool_size=2,
                              name=f'Maxpool_func-{layerset}-{num}')(f_ten)
  s_ten = layers.MaxPooling2D(pool_size=2,
                              name=f'Maxpool_sparse-{layerset}-{num}')(s_ten)

  return f_ten, s_ten

def make_conv(f_ten, s_ten):
  """Make convolutional layers of VGG-16-BN."""
  f_ten, s_ten = make_sub(f_ten, s_ten, 1, 2, FILT1)
  f_ten, s_ten = make_sub(f_ten, s_ten, 2, 2, FILT2)
  f_ten, s_ten = make_sub(f_ten, s_ten, 3, 3, FILT3)
  f_ten, s_ten = make_sub(f_ten, s_ten, 4, 3, FILT4)
  f_ten, s_ten = make_sub(f_ten, s_ten, 5, 3, FILT5)
  return f_ten, s_ten
