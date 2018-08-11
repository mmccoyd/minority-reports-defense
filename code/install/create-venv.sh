#! /bin/sh

# Create python venv with close to codeocean's package versions.

# Venv named as: Minority Reports Defense - Code Ocean (mrdco-env)

# Venv
python3 -m venv ~/venv/mrdco-env
source ~/venv/mrdco-env/bin/activate

# Pip
pip3 install --upgrade pip==18.0  # latest 

# Tensorflow
pip3 install --upgrade tensorflow==1.5.0
# CodeOcean has tensorflow 1.4. on python 3.5
# But 3.5 only has source security updates.
# If match CodeOceans tensorflow 1.4, for CodeOcean's python 3.5,
#   tensorflow warns about running on python 3.6 instead of expected 3.5.

# Keras
pip3 install --upgrade keras==2.2.2


###
# For developers

# Pylint
pip3 install --upgrade pylint
