#! /bin/sh

# Create python venv with tf 1.15

# Venv named as: Minority Reports - foo  (mr_foo)

VENV='mr_tf15'
TF='1.15.0-rc2'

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
