# Start Docker container to run mounted notebooks, code, results.

# Usage:
#  code % ./bin/dock_profiler_run.sh

# Image has 3rd party packages plus our code and notebooks.
#
# Run: mounts local datasets, code, notebooks and results
#      uses GPU or not based on machine
# Ports: notebook: 8888, tensorboard: 6006

IMG='tf-profiler'
HOSTNAME=$IMG

# User base directiories
HOME_LOCAL=${HOME}/.local

# Code based directories
LOC_RESULTS=${PWD}/../results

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

# Run image
docker run -it --rm \
  --user $(id -u):$(id -g) \
  -p 127.0.0.1:6006:6006 \
  --mount type=bind,src=$HOME_LOCAL,dst=${DOC_HOME}/.local \
  --mount type=bind,src=$LOC_RESULTS,dst=/tf/results \
  $GPUS \
  --hostname $HOSTNAME \
  --name $HOSTNAME \
  $IMG
