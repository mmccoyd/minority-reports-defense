#!/bin/bash

# Train and attack MNIST. For demo purposes.

# Run from code/. Results will go in ../results/

# Add Conda to PATH (for use on Code Ocean)
if [ -f /opt/conda/bin ]
  export PATH=/opt/conda/bin:$PATH

# Move to top of python package tree
cd src

# Log software versions
# python3 -m test.main_versions > ../../results/versions 2>&1

# Train models for each repetition [0..n]
python3 -m main_trainmodels -trim 3000 -repeats 1 -epochs 5  # takes 1 min
# ../results/store_base/
#   dataset[0..n]
#   models[0..n]
