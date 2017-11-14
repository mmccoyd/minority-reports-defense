## gtsrb_cnn.py -- CNN architecture for GTSRB.
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>,
##                     Xinyu Liu <xinyuliu@berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Keras based GTSRB NNs, presented in the paper
A Committee of Neural Networks for Traffic Sign Classification.

CNN:
MLP:
"""

from keras.layers import Input
from keras.layers import Dense, Dropout, Activation, Flatten
from keras.layers import Conv2D, MaxPooling2D
from keras.layers import BatchNormalization
from keras.models import Model

from data import NORMALIZATION_AXIS  # for batch normalization

CONF_FILE = 'gtsrb_nn.conf'


class OurCNN(Model):
  """
  Neural Network models used in the paper,
  "A Committee of Neural Networks for Traffic Sign Classification,"
  to classify GTSRB dataset.

  Properties image_size, num_channels, num_labels are needed for Carlini attack.
  """
  # pylint: disable=too-few-public-methods

  @classmethod
  def fromconfigfile(cls, cfg_file_obj):
    """Build the NN from config file."""
    with cfg_file_obj as conf_file:
      line = conf_file.readline().split(' ')
    (img_size, channels, num_labels, nn_name) = line
    return cls(int(img_size), int(channels), int(num_labels), nn_name)

  def __init__(self, img_size, channels, num_labels, nn_name='CNN', save=False):
    """Build the NN, CNN or MLP from parameter arguments."""
    # Save parameters to file
    if save:
      with open(CONF_FILE, 'w') as conf_file:
        conf_file.write("{} {} {} {}".format(
          img_size, channels, num_labels, nn_name))

    # Save properties needed by Carlini attack.
    self.image_size = img_size
    self.num_channels = channels
    self.num_labels = num_labels
    # Helper properties
    self.inputshape = (img_size, img_size, channels)
    self.nn_name = nn_name

    # Inputs
    inputs = Input(shape=(img_size, img_size, channels))

    # Build the CNN
    if nn_name == 'CNN':
      con1 = 100
      con2 = 150
      con3 = 250
      den1 = 200
      print('NN {}: con {} con {} con {} dense {}'.format(
        nn_name, con1, con2, con3, den1))

      lay = Conv2D(con1, (3, 3), use_bias=True)(inputs)
      lay = Activation('tanh')(lay)

      lay = MaxPooling2D(pool_size=(2, 2))(lay)

      lay = Conv2D(con2, (4, 4), use_bias=True)(lay)
      lay = Activation('tanh')(lay)

      lay = MaxPooling2D(pool_size=(2, 2))(lay)

      lay = Conv2D(con3, (3, 3), use_bias=True)(lay)
      lay = Activation('tanh')(lay)

      lay = MaxPooling2D(pool_size=(2, 2))(lay)
      lay = Flatten()(lay)

      lay = Dense(den1, use_bias=True)(lay)
      lay = Activation('tanh')(lay)

      lay = Dense(num_labels, use_bias=True)(lay)
      lay = Activation('tanh')(lay)

    # Init parent
    super(OurCNN, self).__init__(inputs=inputs, outputs=lay)

# TODO:
# Explore BatchNormalization, other activation functions,
