#!/bin/bash

# Train and attack MNIST. For demo purposes.

# Run from code/. Results will go in ../results/


# Move to top of python package tree
cd src

# Log software versions
python3 -m test.main_versions > ../../results/versions 2>&1

# Train models for each repetition [0..n]
python3 -m main_trainmodels -trim 700 -repeats 2 -epochs 2
# ../results/store_base/
#   dataset[0..n]
#   models[0..n]
