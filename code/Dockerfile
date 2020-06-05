# Create notebook server container with Minority Report requirements and code.

# Create with:
#   code %  docker build --tag mr-tf .
#
# Run may optionally mount project code and intended results directories
# (See code/bin/docker_run.sh)
# code % \
#   docker run -it -u $(id -u):$(id -g) --rm \
#   -p 127.0.0.1:8888:8888
#   --name test-tf   
#   mr-tf

#    --mount type=bind,src=$PWD/code,dst=/tf/code \
#    --mount type=bind,src=$PWD/results,dst=/tf/results \


###### ARGS
# Image for GPU works with or without GPU.
ARG TF_IMAGE=tensorflow/tensorflow:2.2.0-gpu
#ARG TF_IMAGE=tensorflow/tensorflow:2.2.0-gpu-jupyter

######

# From Tensorflow Image
FROM $TF_IMAGE

# Upgrade pip
RUN pip install --no-cache-dir --upgrade pip setuptools

# Install requirements
COPY requirements.txt /tmp/
RUN pip install --no-cache-dir --requirement /tmp/requirements.txt

# Copy code
WORKDIR /tf/code
COPY . .

# Volumes
#RUN mkdir /tf/results
#VOLUME /tf/results

#WORKDIR /tf

# CMD: Use whatever tensorflow sets


# TODO: dockerfile from stdin
# 