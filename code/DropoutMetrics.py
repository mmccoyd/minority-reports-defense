## DropoutMetrics.py - Ensemble MNIST CNN with single areas of image dropped out
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>,
##                     Won Park <wonpark@berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
This program is designed to run a neural net for MNIST digit classification
with a portion of the image whited out
"""

import argparse
from collections import defaultdict
from contextlib import ExitStack, redirect_stdout
from time import localtime, strftime, time

import keras
from keras.layers import Input, Activation
from keras.layers import GaussianNoise
from keras.models import Model
from keras import backend as K
import numpy as np
import tensorflow as tf

from data import IM_SZ, IM_C, INPUT_SHAPE, PARTS, NUM_LABELS
import data.mnist
from data.generator import GenFactory
from cnn import OurCNN
from layer_report import LayerClassRate
from layer_report import find_rates, print_rates, print_rates_head

from AreaDropoutLayer import AreaDropOutLayer

MODEL_NAME = 'LeNet'  # Model BN is not suited for small training sets.

OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore
VERBOSE_TRAIN = 2   # 0= nothing,  1: 2 + batches progress,  2: time, results
VERBOSE_EVAL = 2

PICTURE_SIZE = 28
FILE_LOCATION = "../results/" + strftime("%Y_%m_%d_%a_%H%M%S_%Z", localtime()) + ".txt"


def confidence(_y_true, y_pred):
  """Return confidence of top output label."""
  return tf.reduce_mean(tf.reduce_max(y_pred, axis=1), name='confidence')


#Outdated. Needs Update. Do NOT use.
def run_trials(args):
  """Test."""
  # pylint: disable=too-many-locals,too-many-branches

  now = strftime("%Y_%m_%d_%a_%H%M%S_%Z", localtime())
  print(now)

  with ExitStack() as stack:
    if args.log:
      log = stack.enter_context(open('../results/' + now + '.txt', 'w'))
      stack.enter_context(redirect_stdout(log))

    # Get data and generator
    (x_train, y_train), (_x_test, _y_test) = data.mnist.load_data(args.trim)
    gen = GenFactory(x_train, y_train)

    # Create empty results list {part: {metric: [trial_1, trial_2, ...]}}
    trials_list = defaultdict(lambda: defaultdict(list))

    temp = []

    for _rep in range(args.repeats):
      gen.randomize()

      # Make predict model
      cnn_logit = OurCNN(IM_SZ, IM_C, NUM_LABELS, cnn_name=MODEL_NAME)

      # use our own AreaDropout layer as start of model_soft
      # Image -> AreaDrop -> cnn_logit-> softmax

      # Make train model, wrapping cnn_logit in a softmax
      place_img = Input(shape=INPUT_SHAPE, name='img')
      lay_noise = AreaDropOutLayer((args.cornerX, args.cornerY), args.size)(place_img) # Placeholder for LayerAreaDrop
      lay_logit = cnn_logit(lay_noise)
      model_soft = Model(inputs=place_img,
                         outputs=Activation('softmax')(lay_logit))
      model_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
                         optimizer=OPTIMIZER, metrics=['accuracy', confidence])

      # Train
      model_soft.fit_generator(
        gen.train(), gen.train_batches,
        validation_data=gen.valid(), validation_steps=gen.valid_batches,
        epochs=args.epochs, verbose=VERBOSE_TRAIN,)


      # Evaluate

      for part, my_gen, batches in [
          ('train', gen.train(as_tuple=False), gen.train_batches,),
          ('valid', gen.valid(as_tuple=False), gen.valid_batches,),
      ]:
        eval_res = model_soft.evaluate_generator(my_gen, batches)
        for met, val in zip(model_soft.metrics_names, eval_res):
          trials_list[part][met].append(val)

    # Report accuracy

    print(' '.join(model_soft.metrics_names), 'standard deviations')
    for part, dic in [(p, trials_list[p]) for p in PARTS]:
      for met, vals in dic.items():
        trials_list[part][met] = (np.mean(vals), np.std(vals))
      print_rates(part, trials_list[part], model_soft.metrics_names)

    print('Epochs: {0.epochs}  Repeats: {0.repeats}.'.format(args))
    print('Done\n')

    return trials_list

def verbose_run_trials(args):
  """Test."""
  # pylint: disable=too-many-locals,too-many-branches

  now = strftime("%Y_%m_%d_%a_%H%M%S_%Z", localtime())
  print(now)

  with ExitStack() as stack:
    if args.log:
      log = stack.enter_context(open('../results/' + now + '.txt', 'w'))
      stack.enter_context(redirect_stdout(log))

    # Get data and generator
    (x_train, y_train), (_x_test, _y_test) = data.mnist.load_data(args.trim)
    gen = GenFactory(x_train, y_train)

    # Create empty results list {part: {metric: [trial_1, trial_2, ...]}}
    trials_list = dict()
    results_dict = dict()

    # tr = tracker.SummaryTracker()

    #Create Model and save weights
    cnn_logit = OurCNN(IM_SZ, IM_C, NUM_LABELS, cnn_name=MODEL_NAME)
    cnn_logit.save_weights('initial_weights_model.h5')

    # use our own AreaDropout layer as start of model_soft
    # Image -> AreaDrop -> cnn_logit-> softmax

    # Make train model, wrapping cnn_logit in a softmax
    place_img = Input(shape=INPUT_SHAPE, name='img')
    dropout_layer = AreaDropOutLayer()
    lay_drop = dropout_layer(place_img)
    lay_logit = cnn_logit(lay_drop)
    model_soft = Model(inputs=place_img,
                       outputs=Activation('softmax')(lay_logit))
    model_soft.compile(loss=keras.losses.sparse_categorical_crossentropy,
                       optimizer=OPTIMIZER, metrics=['accuracy', confidence])


    # Predict some extra metrics (more for use later)
    # Model to create extra metrics from input images
    img = Input(shape=INPUT_SHAPE, name='img')
    gold_int = Input(shape=(1,), dtype=tf.int64, name='gold_int')
    dropout_layer_evaluate = AreaDropOutLayer()
    lay_noise_extra = dropout_layer_evaluate(img) # Placeholder for LayerAreaDrop
    lay_logit = cnn_logit(lay_noise_extra)
    lay_are_x = LayerClassRate()([gold_int, lay_logit])
    model_rates = Model(inputs=[img, gold_int],
                        outputs=lay_are_x)



    #How many pixels are skipped per iteration
    XSKIP = 1
    YSKIP = 1

    #Starting / Ending Pixel values
    xStart = 0
    xEnd = PICTURE_SIZE - args.size + 1

    yStart = 0
    yEnd = PICTURE_SIZE - args.size + 1

    if args.testing:
      xStart = 10
      xEnd = 12

      yStart = 10
      yEnd = 12

    #Set window size
    dropout_layer.setSize(args.size)
    dropout_layer_evaluate.setSize(args.size)

    with open(FILE_LOCATION, 'w') as f:
      f.write(str(args.size) + "\n")


    for i in range(yStart, yEnd , YSKIP):
       for j in range(xStart, xEnd , XSKIP):
        timestart = time()

        #Print what pixel we are on
        print((i,j))

        #Dictionary to hold inidvidual digit error for validation set
        results_dict[(i,j)] = dict()

        #Dictionary to hold overall error rates
        trials_list[(i,j)] = defaultdict(lambda: defaultdict(list))

        #Set appropriate dropout window
        dropout_layer.setCorner((i,j))
        dropout_layer_evaluate.setCorner((i,j))

        for _rep in range(args.repeats):
          #Reload the initial weights
          cnn_logit.load_weights('initial_weights_model.h5')
          gen.randomize()


          # Train
          model_soft.fit_generator(
            gen.train(), gen.train_batches,
            validation_data=gen.valid(), validation_steps=gen.valid_batches,
            epochs=args.epochs, verbose=VERBOSE_TRAIN,)


          # Evaluate


          # Score for each partition
          for part, my_gen, batches in [
              ('train', gen.train(as_tuple=False), gen.train_batches,),
              ('valid', gen.valid(as_tuple=False), gen.valid_batches,),
          ]:
            # Our classification rates on input images
            #print('\n{}'.format(part))

            are_x = model_rates.predict_generator(my_gen, batches,
                                                  verbose=VERBOSE_EVAL)
            rates = find_rates(are_x)

            ##Gather data on error rate for individual digits from the validation sets
            #We only care about data from validation set
            if part == "valid":

              #Temporarily holder for digit error rate
              temp_holder = dict()

              #Recreate generator for validation set
              valid_data_generator = gen.valid(as_tuple=False)
              batch_classes = []

              #Recreate list of labels used in validation set
              for _ in range(gen.valid_batches):
                batch = next(valid_data_generator)
                batch_classes.extend(batch[1])



              #Iterate through list of validation labels and check which digit errored
              for x in range(len(batch_classes)):
                label = batch_classes[x]
                if label not in temp_holder:
                  temp_holder[label] = (0,0)
                if are_x[x]:  #If the x-th value resulted in a correct prediction...
                  temp_holder[label] = (temp_holder[label][0], temp_holder[label][1] + 1)
                else:
                  temp_holder[label] = (temp_holder[label][0] + 1, temp_holder[label][1] + 1)

              #Iterate through labels and calculate the error percentage as single number
              #Also append result to the results_dict
              for label in temp_holder:
                error_rate = float(temp_holder[label][0]) / float(temp_holder[label][1])
                if label not in results_dict[(i,j)]:
                  results_dict[(i,j)][label] = []
                results_dict[(i,j)][label].append(error_rate)

            for key, vals in rates.items():
              trials_list[(i,j)][part][key].append(vals)

        timeend = time()
        print("Took {:5.0f} seconds".format(timeend-timestart))

        # Report accuracy
        # print_rates_head(trials_list['train'])
        for part, dic in [(p, trials_list[(i,j)][p]) for p in PARTS]:
          for met, vals in dic.items():
            trials_list[(i,j)][part][met] = (np.mean(vals), np.std(vals))
          # print_rates(part, trials_list[part])

    #Calculate the mean + std dev. for all digits across all repeats
    for corner in results_dict:
      for values in results_dict[corner]:
        results_dict[corner][values] = (np.mean(results_dict[corner][values]),
                                          np.std(results_dict[corner][values]))


    print('Epochs: {0.epochs}  Repeats: {0.repeats}.'.format(args))
    print('Done\n')

    return trials_list, results_dict






#Outdated and needs update. Do NOT use
def run_window_size():
  # DROPOUT_SIZES = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26] #The size of the drop-out window (even sizes are better)
  DROPOUT_SIZES = [20]

  error = []
  stdDev = []
  for size in DROPOUT_SIZES:
    corner = PICTURE_SIZE / 2 - size / 2
    measurements = parse_args((corner, corner) , size)

    error.append(1 - measurements["valid"]["acc"][0])
    stdDev.append(measurements["valid"]["acc"][1])



  #Writes data into a txt file so that the data can be plotted later
  #The data is plotted in such a way that the .txt file is human readable and editable
  #Each value is plotted one per line. The y-axis data is plotted after the line "Y-Axis"
  #Ex: If the data is x-axis: [2,4] and y-axis: [0.9, 0.8]
  #the file will look like:
  #2
  #4
  #Y-Axis:
  #0.9
  #0.8
  with open(FILE_LOCATION, 'w') as f:
    for s in DROPOUT_SIZES:
      f.write(str(s) + '\n')
    f.write("Y-Axis:\n")
    for s in accuracy:
      f.write(str(s) + '\n')
    f.write("Std:\n")
    for s in stdDev:
      f.write(str(s) + '\n')


def run_trials(args):

  with open(FILE_LOCATION, 'a') as f:

    measurements, label_results = verbose_run_trials(args)
    for corner in measurements.keys():
      f.write(str((corner, 1 - measurements[corner]["valid"]["gold"][0],
                      measurements[corner]["valid"]["gold"][1])) + '\n')
      f.write(str(label_results[corner]) + "\n")

def parse_args(size):
  """Parse arguments."""
  parser = argparse.ArgumentParser(add_help=True, description=__doc__)
  parser.add_argument(
    '-epochs', metavar='epochs', dest='epochs', type=int,
    default=1,  # 10 works, 20 good, 30-40 max for MNIST
    help="Number of training steps.",
  )
  parser.add_argument(
    '-repeats', metavar='repeats', dest='repeats', type=int,
    default=3,  # 3 at min, 5 is good, 10 is sufficient
    help="Number of repetitions of experiments to find median.",
  )
  parser.add_argument(
    '-trim', metavar='trim', dest='trim', type=int,
    default=None,  # 700 fast, 6000 decent,  None full data
    help="When to stop reading data for train/val sets.",
  )
  parser.add_argument(
    '-log', metavar='log', dest='log', type=bool,
    default=False,
    help="Whether prints should go to log file.",
  )

  parser.add_argument(
    '-size', metavar='size', dest='size', type=int,
    default=size,
    help="Size of window.",
  )
  parser.add_argument(
    '-testing', metavar='testing', dest='testing', type=bool,
    default=False,
    help="Whether to just do a few pixels.",
  )

  args = parser.parse_args()

  with open(FILE_LOCATION + "_parameters", 'w') as f:
    f.write(strftime("%Y_%m_%d_%a_%H%M%S_%Z" + "\n", localtime()))
    f.write("Epochs: " +  str(args.epochs) + "\n")
    f.write("Repeats: " +  str(args.repeats) + "\n")
    f.write("Trim: " +  str(args.trim) + "\n")
    f.write("Window size: " +  str(args.size) + "\n")

  run_trials(args)

if __name__ == '__main__':
  parse_args(8)
