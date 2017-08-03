## cnn.py - predictive convolutional neural network for MNIST
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Keras based (E)MNIST CNNs.

Two CNNs:
 'BN' is keras example model but with dropout changed to BatchNormalization.
 'LeNet' is LeNet-5 type tensorflow example one.
"""

from keras.layers import Input
from keras.layers import Dense, Dropout, Activation, Flatten
from keras.layers import Conv2D, MaxPooling2D
from keras.layers import BatchNormalization
from keras.models import Model

from data import NORMALIZATION_AXIS  # for batch normalization

class OurCNN(Model):
  """Prediction CNN."""
  # pylint: disable=too-few-public-methods
  def __init__(self, img_size: int, channels: int, num_labels: int,
               cnn_name: str = 'BN') -> Model:
    """Build the CNN."""

    # Inputs
    inputs = Input(shape=(img_size, img_size, channels))

    # Build the CNN
    if cnn_name == 'BN': # Keras MNIST CNN + BatchNormal   not 2x Dropout
      # For EMNIST
      # initially used keras.optimizers.Adadelta() with this
      con1 = 32
      con2 = 64
      den1 = 128
      print('CNN {}: con:{} BN con:{} BN dense:{} BN BN'.format(
        cnn_name, con1, con2, den1))

      lay = Conv2D(con1, (3, 3), use_bias=False)(inputs)
      lay = BatchNormalization(axis=NORMALIZATION_AXIS)(lay)
      lay = Activation('relu')(lay)

      lay = Conv2D(con2, (3, 3), use_bias=False)(lay)
      lay = BatchNormalization(axis=NORMALIZATION_AXIS)(lay)
      lay = Activation('relu')(lay)

      lay = MaxPooling2D(pool_size=(2, 2))(lay)
      lay = Flatten()(lay)

      lay = Dense(den1, use_bias=False)(lay)
      lay = BatchNormalization(axis=1)(lay)
      lay = Activation('relu')(lay)

      lay = Dense(num_labels, use_bias=False)(lay)
      lay = BatchNormalization(axis=1, name='logit')(lay)

    elif cnn_name == 'LeNet': # Tensorflow tutorial MNIST CNN aka LeNet-5
      # For MNIST
      # initially used keras.optimizers.Adam(lr=1e-4) with this
      con1 = 32
      con2 = 64
      den1 = 1024
      drop = 0.5
      print('CNN {}: con:{} con:{} dense:{} drop:{:4.2f}'.format(
        cnn_name, con1, con2, den1, drop))

      lay = Conv2D(con1, (5, 5), use_bias=True)(inputs)
      lay = Activation('relu')(lay)

      lay = MaxPooling2D(pool_size=(2, 2))(lay)

      lay = Conv2D(con2, (5, 5), use_bias=True)(lay)
      lay = Activation('relu')(lay)

      lay = MaxPooling2D(pool_size=(2, 2))(lay)
      lay = Flatten()(lay)

      lay = Dense(1024, use_bias=True)(lay)
      lay = Activation('relu')(lay)

      lay = Dropout(drop)(lay)

      lay = Dense(num_labels, use_bias=True, name='logit')(lay)

    else:
      assert False, cnn_name

    # Init parent
    super(OurCNN, self).__init__(inputs=inputs, outputs=lay)

    # Save the inputs  (Needed as properties by Nic's attack.)
    # properties that CNN does not already have
    self.image_size = img_size
    self.num_channels = channels
    self.num_labels = num_labels
