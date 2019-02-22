# Putting project on code ocean

# Run Env
* Packages
  - Base: Python 3.5 w/ Tensorflow 1.4, CUDA 8
  - no extra packages needed for the below
* Setup Script
  - Install Conda (gives python 3.7)
  - Install keras, tensorflow (reverting python to 3.6)


````
#!/bin/bash
set -e

echo 'Initial PATH:'
echo 'PATH: ' $PATH
echo

# Add Conda
set -x
export PATH=/opt/conda/bin:$PATH
install=Miniconda3-latest-Linux-x86_64.sh
curl -O https://repo.continuum.io/miniconda/$install
bash $install -b -p /opt/conda
rm $install
set +x
echo

echo 'End Conda install.'
echo '$PATH: ' $PATH
echo

# Avoid changing .bashrc in setup, leave to run.sh
#echo 'export PATH=/opt/conda/bin:$PATH' >> ~/.bashrc

# Status
echo 'python: ' `python --version`
echo
echo 'conda info:'
conda info
conda env list
conda list
echo

# Add packages
set -x
#conda install python=3.6
conda install tensorflow=1.10 keras==2.2.0 matplotlib pillow graphviz pydot
set +x
echo

# Status
echo 'python: ' `python --version`
echo
echo 'conda info:'
conda info
conda env list
conda list
echo
````


# Data
- Enable the mnist data set
- MNIST is loaded as ../data/MNIST/foo-*-*-ubyte


# Code
- Drag contents of code/ into upload dialog for code/
- create bogus program to set as master, then set run.sh as master.

run.sh
````
#!/bin/bash
# Train and attack MNIST. For demo purposes.

# Run from code/. Results will go in ../results/

# Add Conda to PATH
export PATH=/opt/conda/bin:$PATH

# Move to top of python package tree
cd src

# Log software versions
python3 -m test.main_versions > ../../results/versions 2>&1

# Train models
python3 -m main_trainmodels -trim 700 -repeats 2 -epochs 2
````


# Results

Files saved to /results will appear on right



