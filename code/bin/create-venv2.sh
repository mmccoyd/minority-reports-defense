#! /bin/sh

# Create python venv with tf2

# Venv named as: Minority Reports - foo  (mr_foo)

VENV='mr_tf2'
TF='2.0.0'

echo creating $VENV with tf $TF

# Venv w/ updates
python3 -m venv ~/venv/$VENV
source ~/venv/$VENV/bin/activate
pip3 install --upgrade pip setuptools


# Tensorflow
pip3 install --upgrade tensorflow==$TF \
		 pandas pyyaml scipy pandas matplotlib pydot

exit


###
# For developers

# Pylint
pip3 install --upgrade pylint
