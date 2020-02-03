## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Test cnn code"""

import os
import cnn
import datetime

DIR_NAME = '../../areadefense_experiments/{datetime}/'
TIME_FORMAT = "%Y%m%d_%H%M%S"  # YYYYMMDD_HHMMSS

def main():

  now_ = datetime.datetime.now().strftime(TIME_FORMAT)
  dir = DIR_NAME.format(datetime=now_)
  os.mkdir(dir)
  os.chdir(dir)


  cnn1 = cnn.OurCNN(28, 1, 10, 'BN', save=True)

  #cnn2 = cnn.OurCNN.fromconfigfile()


if __name__ == '__main__':
  main()
  print('done')
