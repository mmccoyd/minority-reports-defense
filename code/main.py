## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
Train and validate MNIST model.

"""

from time import localtime, strftime

import keras
from keras.layers import Activation
from keras.models import Model

from data import IM_SZ, IM_C
import data.mnist
from data.generator import MyGen
from k_model import OurModel

DATA_RANGE = slice(None, 1000) # Just part of MNIST train data. Use LeNet model
#DATA_RANGE = slice(None, None) # All of MNIST train data. Can use BN model
NUM_LABELS = 10

MODEL_NAME = 'LeNet'  # Model BN is not suited for small training sets.

OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore
EPOCHS = 10


def main():
  """Test."""
  now = strftime("%Y_%m_%d_%a_%H%M%S_%Z", localtime())
  print(now)

  with open('../results/' + now + '.txt', 'w') as result_file:

    # Get data and generator
    (x_train, y_train), (_x_test, _y_test) = data.mnist.load_data(DATA_RANGE)
    gen = MyGen(x_train, y_train)

    # Work with it
    gen.randomize()
    model_logit = OurModel(IM_SZ, IM_C, NUM_LABELS, model_name=MODEL_NAME)

    # Make train model, wrapping model_logit in a softmax
    model_soft = Model(inputs=model_logit.inputs,
                       outputs=Activation('softmax')(model_logit.outputs[0]))
    model_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
                       optimizer=OPTIMIZER, metrics=['accuracy'])

    # Train
    model_soft.fit_generator(
      gen.train(), gen.train_batches,
      validation_data=gen.valid(), validation_steps=gen.valid_batches,
      epochs=EPOCHS, verbose=1,)
    #print()

    result_file.write('done\n')

if __name__ == '__main__':
  main()
