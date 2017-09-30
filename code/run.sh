#!/bin/bash

# By default, this script does a small dataset, no repetion, short training run
# to save GPU and disk usage.

python3 main_trainmodels.py -trim 700 -repeats 1 -epochs 10 -doall
python3 main_gridpredict.py -doall
