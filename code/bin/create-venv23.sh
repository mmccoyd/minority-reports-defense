#! /bin/sh

# Create python venv with tf2

# Venv named as: Minority Reports - foo  (mr_foo)

VENV='mr_tf23'

echo creating $VENV

# Venv w/ updates
python3 -m venv ~/venv/$VENV
source ~/venv/$VENV/bin/activate
pip3 install --upgrade pip setuptools wheel

# Needed packages
pip3 install tensorflow==2.3.0
pip3 install -r requirements.txt

exit


###
# For developers

# Pylint
pip3 install --upgrade pylint
