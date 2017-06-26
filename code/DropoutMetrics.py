## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""
This program is designed to run the neural net in code/main.py with different DropoutLayer sizes. 
(The code is copied and is exactly the same)

The program is designed into two parts:

1) collect_data() runs the code (identical to main.py) several times, passing in the window sizes specified in 
DROP_OUT SIZES. It will then write the data to a specified file.

Variables to note:
  DROPOUT_SIZES: an array containing the sizes you wish to test

  Also pay attention /modify to the args in parse_args() 

2) plot() reads data from the file and plots the data.

These are two separate functions and do not have to be called in the same run of the program.
"""

import argparse
from time import localtime, strftime
from collections import defaultdict
from contextlib import ExitStack, redirect_stdout

import keras
from keras.layers import Input, Activation
from keras.layers import GaussianNoise
from keras.models import Model
import numpy as np
import tensorflow as tf

from data import IM_SZ, IM_C, INPUT_SHAPE, PARTS, NUM_LABELS
import data.mnist
from data.generator import MyGen
from model import OurModel
from layer_report import LayerClassRate
from layer_report import find_rates, print_rates, print_rates_head

from AreaDropoutLayer import AreaDropOutLayer

MODEL_NAME = 'LeNet'  # Model BN is not suited for small training sets.

OPTIMIZER = keras.optimizers.Adadelta()  # not really change anymore
VERBOSE_TRAIN = 2   # 0= nothing,  1: 2 + batches progress,  2: time, results
VERBOSE_EVAL = 2

PICTURE_SIZE = 28
FILE_LOCATION = "../results/MovingWindow_Size10.txt"

def confidence(_y_true, y_pred):
  """Return confidence of top output label."""
  return tf.reduce_mean(tf.reduce_max(y_pred, axis=1), name='confidence')

def main(args):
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
    gen = MyGen(x_train, y_train)

    # Create empty results list {part: {metric: [trial_1, trial_2, ...]}}
    trials_list = defaultdict(lambda: defaultdict(list))

    temp = []

    for _rep in range(args.repeats):
      gen.randomize()

      # Make predict model
      model_logit = OurModel(IM_SZ, IM_C, NUM_LABELS, model_name=MODEL_NAME)

      # use our own AreaDropout layer as start of model_soft
      # Image -> AreaDrop -> model_logit-> softmax

      # Make train model, wrapping model_logit in a softmax
      place_img = Input(shape=INPUT_SHAPE, name='img')
      lay_noise = AreaDropOutLayer((args.cornerX, args.cornerY), args.size)(place_img) # Placeholder for LayerAreaDrop
      lay_logit = model_logit(lay_noise)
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
          # if part == "valid" and met == "acc":
          #   temp.append( 1- val)  # mjm: why, when already in trials_list?

     
    # Report accuracy
    
    print(' '.join(model_soft.metrics_names), 'standard deviations')
    for part, dic in [(p, trials_list[p]) for p in PARTS]:
      for met, vals in dic.items():
        trials_list[part][met] = (np.mean(vals), np.std(vals))
      print_rates(part, trials_list[part], model_soft.metrics_names)

    print('Epochs: {0.epochs}  Repeats: {0.repeats}.'.format(args))
    print('Done\n')

    return trials_list

def parse_args(corner, size):
  """Parse arguments."""
  parser = argparse.ArgumentParser(add_help=True, description=__doc__)
  parser.add_argument(
    '-epochs', metavar='epochs', dest='epochs', type=int,
    default=8,  # 10 works, 20 good, 30-40 max for MNIST
    help="Number of training steps.",
  )
  parser.add_argument(
    '-repeats', metavar='repeats', dest='repeats', type=int,
    default=3,  # 3 at min, 5 is good, 10 is sufficient
    help="Number of repetitions of experiments to find median.",
  )
  parser.add_argument(
    '-trim', metavar='trim', dest='trim', type=int,
    default=5000,  # 1000 fast, 6000 decent,  None full data
    help="When to stop reading data for train/val sets.",
  )
  parser.add_argument(
    '-log', metavar='log', dest='log', type=bool,
    default=False,
    help="Whether prints should go to log file.",
  )

  parser.add_argument(
    '-cornerX', metavar='cornerX', dest='cornerX', type=int,
    default=corner[0],
    help="X-coord of upper-left corner of window.",
  )

  parser.add_argument(
    '-cornerY', metavar='cornerY', dest='cornerY', type=int,
    default=corner[1],
    help="Y-coord of upper-left corner of window.",
  )

  parser.add_argument(
    '-corner', metavar='size', dest='size', type=int,
    default=size,
    help="Size of window.",
  )

  args = parser.parse_args()
  data_results = main(args) 

  print('Done.')
  
  return data_results

def run_window_size():
  # DROPOUT_SIZES = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26] #The size of the drop-out window (even sizes are better)
  DROPOUT_SIZES = [26]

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


def run_window_track(window_size):
  XSKIP = 2  #How many pixels are skipped per iteration
  YSKIP = 2
  data = {}

  xValue = []
  yValue = []
  zValue = []
  stdDev = []

  with open(FILE_LOCATION + "_human", 'w') as f:
    for i in range(0, PICTURE_SIZE - window_size, XSKIP):
       for j in range(0, PICTURE_SIZE - window_size, YSKIP):
        measurements = parse_args((i, j) , window_size)
      
        xValue.append(i)
        yValue.append(j)
        zValue.append(1 - measurements["valid"]["acc"][0])
        stdDev.append(measurements["valid"]["acc"][1])


        f.write(str(((i,j), 1 - measurements["valid"]["acc"][0], measurements["valid"]["acc"][1])) + '\n')


  with open(FILE_LOCATION, 'w') as f:
    for s in xValue:
      f.write(str(s) + '\n')
    f.write("Y-Axis:\n")
    for s in yValue:
      f.write(str(s) + '\n')
    f.write("Z-Axis::\n")
    for s in zValue:
      f.write(str(s) + '\n')



  # import matplotlib.pyplot as plt 
  # from mpl_toolkits.mplot3d import Axes3D


  # fig = plt.figure()
  # ax = Axes3D(fig)

  # ax.scatter(xValue, yValue, zValue)
  # plt.show()


def plot2():
  #Constants
  XAXIS = 0
  YAXIS = 1
  ZAXIS = 2
  STDDEV = 3

#Make sure this is called only if data exists
def plot():

  #Constants
  XAXIS = 0
  YAXIS = 1
  STDDEV = 2

  dropout_sizes = []
  error = []
  stdDev  = []
  dataType = XAXIS 


  #Read the data from the text file
  with open(FILE_LOCATION, 'r') as f:
    f.seek(0)  #In case we want to plot the same file multiple times
    for line in f:
      data_point = line.rstrip('\n')
      if data_point == "Y-Axis:":
        dataType = YAXIS
        continue
      if data_point == "Std:":
        dataType = STDDEV
        continue


      if dataType == XAXIS: 
        dropout_sizes.append(float(data_point))
      elif dataType == YAXIS:
        error.append(float(data_point))
      else:
        stdDev.append(float(data_point))


  import matplotlib.pyplot as plt 

  #TODO: Add more details to plot (e.g. axis labels, title, etc.)
  plt.plot(dropout_sizes, error)
  plt.errorbar(dropout_sizes, error, stdDev, linestyle='None', marker='o')
  plt.savefig("Plot1.pdf")
  plt.show()

  
if __name__ == '__main__':
  # run_window_size()  #Comment out if you don't want to re-run the experiment and already have data ready
  run_window_track(10)
  # plot() #Comment out if you don't want to immediately plot data