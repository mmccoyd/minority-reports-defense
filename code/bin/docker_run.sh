# Start Docker container to run mounted notebooks, code, results.

# Usage:
#  code % ./bin/docker_run

# Image has 3rd party packages plus our code and notebooks.
#
# Run mounts local datasets, code, notebooks and results.
# Ports: notebook: 8888, tensorboard: 6006

LOC_DATASETS=${HOME}/.keras/datasets
LOC_SRC=${PWD}/src
LOC_NOTEBOOKS=${PWD}/notebooks
LOC_RESULTS=${PWD}/../results
IMG='mr-tf'

docker run -it --rm \
  -u $(id -u):$(id -g) \
  -p 127.0.0.1:8888:8888 \
  -p 127.0.0.1:6006:6006 \
  --mount type=bind,src=$LOC_DATASETS,dst=/root/.keras/datasets \
  --mount type=bind,src=$LOC_SRC,dst=/tf/code/src \
  --mount type=bind,src=$LOC_NOTEBOOKS,dst=/tf/code/notebooks \
  --mount type=bind,src=$LOC_RESULTS,dst=/tf/results \
  --name test-tf \
  --gpus all  \
  $IMG
