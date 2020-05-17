# Start Docker container to run notebooks on code

# Usage:
#  code % ./bin/docker_run

# local docker:
# image w/ 3rd party packages
# mount code/   so notebooks can be run
#
docker run -it --rm \
  -p 127.0.0.1:8888:8888 \
  --mount type=bind,src=${PWD}/notebooks,dst=/tf/code/notebooks \
  --name test-tf \
  mr-tf22 




