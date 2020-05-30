# Start Docker container to run mounted notebooks, code, results.

# Usage:
#  code % ./bin/docker_run

# Image has 3rd party packages plus our code and notebooks.
#
# Run mounts local datasets, code, notebooks and results.
#
docker run -it --rm \
  -p 127.0.0.1:8888:8888 \
  --mount type=bind,src=/Users/${USER}/.keras/datasets,dst=/root/.keras/datasets \
  --mount type=bind,src=${PWD}/src,dst=/tf/code/src \
  --mount type=bind,src=${PWD}/notebooks,dst=/tf/code/notebooks \
  --mount type=bind,src=${PWD}/../results,dst=/tf/results \
  --name test-tf \
  mr-tf22
