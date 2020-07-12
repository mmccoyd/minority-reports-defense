# Start Docker container to run mounted notebooks, code, results.

# Usage:
#  code % ./bin/docker_run.sh

# Image has 3rd party packages plus our code and notebooks.
#
# Run: mounts local datasets, code, notebooks and results
#      uses GPU or not based on machine
# Ports: notebook: 8888, tensorboard: 6006

# User based directories
HOME_CACHE=${HOME}/.cache
HOME_KERAS=${HOME}/.keras
HOME_TFDS=${HOME}/tensorflow_datasets

# Code based directories
LOC_SRC=${PWD}/src
LOC_NOTEBOOKS=${PWD}/notebooks
LOC_RESULTS=${PWD}/../results
IMG='mr-tf'

# DOCKER HOME directory
DOC_HOME=/home/mmccoyd

# Set GPU usage
if [ -e /usr/bin/nvidia-smi ]
then
    echo "Have GPU"
    GPUS='--gpus all'
else
    echo "No GPU"
    GPUS=''
fi

HOSTNAME=mr-docker

# Run image
docker run -it --rm \
  --user $(id -u):$(id -g) \
  -p 127.0.0.1:8888:8888 \
  -p 127.0.0.1:6006:6006 \
  --mount type=bind,src=$HOME_CACHE,dst=${DOC_HOME}/.cache \
  --mount type=bind,src=$HOME_KERAS,dst=${DOC_HOME}/.keras \
  --mount type=bind,src=$HOME_TFDS,dst=${DOC_HOME}/tensorflow_datasets \
  --mount type=bind,src=$LOC_SRC,dst=/tf/code/src \
  --mount type=bind,src=$LOC_NOTEBOOKS,dst=/tf/code/notebooks \
  --mount type=bind,src=$LOC_RESULTS,dst=/tf/results \
  $GPUS \
  --hostname $HOSTNAME \
  --name $HOSTNAME \
  $IMG
