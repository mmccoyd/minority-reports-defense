#!/bin/bash

# THIS IS OLD

# Train and attack MNIST. For demo purposes.

# Run from code/. Results will go in ../results/

# Add Conda to PATH (for use on Code Ocean)
if [ -f /opt/conda/bin ]
  export PATH=/opt/conda/bin:$PATH

# Move to top of python package tree
cd src

# Log software versions
# python3 -m test.main_versions > ../../results/versions 2>&1


### MNIST

###
# Prep Data randomization and splits
python3 -m data.main_randomize

# ../results/store_base/
#   dataset[0..n]

###
# Train all_pixel and occluded models
time python3 -m model.main_train
# Train models for each repetition [0..n]
# 20 epochs gives MNIST val acc all_pixel: ~99.2%, obscured: ~98.9%
# Time: MNIST GPU: 27 min    laptop: 47 min - per repeat
# Time: GTSRB GPU: all_pixel: 13 min, both: 26 min - per repeat

# ../results/store_base/
#   models[0..n]/ model_all_pixel  model_sp_tl_0_0

###
# Get benign predictions, all_pixels and grid
time python3 -m prediction.main_grid_predict
# Time: MNIST GPU: 26 min. laptop: 26 min.
# Time: GTSRB GPU: 2hr 10min - per repeat

# ../results/store_base/
#   preds[0..n].npz

###
# Pick attack targets, first n validation images
time python3 -m prediction.main_pick_targets
# Time: MNIST one repeat 5 seconds

# ../results/attack_q_<data_time>/    add symlink attack_t
#   data_predict_range[n].gz

###
# Quantify success at attacking with size n patch
time python3 -m attack.main_quantify

###
# Get attack predictions, all_pixels and grid
python3 -m main_gridpredict -use-attacks


###
# Compute Metrics
python3 -m metrics.main_metrics # laptop 6000 benign: 2 hr, 20 attacks: 2 min

# -> results/store_base/metrics.gz
# -> results/stroe_base_attack/metrics.gz

##
# Visualize prediction grids
python3 -m plot.main_report




###  GTSRB

###
# Train all_pixel and occluded models
time python3 -m main_trainmodels_gtsrb -repeats 1 -epochs 3
