#!/bin/bash

# By default, this script does a small dataset, no repetion, short training run
# to save GPU and disk usage.


# Data comes in the form defined by date.__init__.py



# Train models
python3 -m main_trainmodels -trim 700 -repeats 1 -epochs 10
# -> ../results/store_base/{dataset{rep}|models{rep}}

# Make prediction grid on normal images
python3 -m main_gridpredict
# -> ../results/store_base/preds{rep}.npz


# Make cross entropy grid
# -> ../results/predict/grids_validation_cross.npz
python3 main_vote_grid.py

# Report on both grids


# Attack Images

# Create
# -> ../results/attacks/<datetime> to be linked to attacks
python3 main attack.py

# Make prediction grid
python3 -m main_gridpredict -use-attacks
# -> ../results/store_base_attack/preds{rep}.npz


# Make cross entropy grid
# -> ../results/predict/grids_attacks_cross.npz

# Report on attack grids
python3 -m plot.report_predicts -attacks
