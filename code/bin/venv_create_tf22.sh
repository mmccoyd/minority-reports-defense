#! /bin/sh

# Create python venv with tf2.2 mostly bare

VENV='tf22'

echo creating $VENV

# Venv w/ updates
python3 -m venv ~/venv/$VENV
source ~/venv/$VENV/bin/activate
pip3 install --upgrade pip setuptools

# Needed packages
pip3 install tensorflow==2.3.0rc1 tensorboard==2.2.0 \
     tensorboard-plugin-profile==2.2.0


exit
###
# For developers

# Pylint
pip3 install --upgrade pylint
