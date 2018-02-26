#!/bin/bash

# By default, this script does a small dataset, no repetion, short training run
# to save GPU and disk usage.


# Data comes in the form defined by date.__init__.py



# Train models
python3 main_trainmodels.py -trim 700 -repeats 1 -epochs 10 -doall
# -> ../results/models/models


# Normal Images

# Make prediction grid
# -> ../results/predict/grids_validation.npz
python3 main_gridpredict.py -doall

# Make cross entropy grid
# -> ../results/predict/grids_validation_cross.npz
python3 main_vote_grid.py

# Report on both grids



# Attack Images

# Create
# -> ../results/attacks/<datetime> to be linked to attacks
python3 main attack.py

# Make prediction grid
# -> ../results/predict/grids_attacks.npz
python3 -m main_gridpredict -doall -attacks foodir

# Make cross entropy grid
# -> ../results/predict/grids_attacks_cross.npz

# Report on attack grids
python3 -m plot.report_predicts -attacks
