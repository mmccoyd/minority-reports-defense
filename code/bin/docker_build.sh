# Create image with Minority Report requirements and code, (shell or notebook).

# Usage:
#  code % ./bin/docker_build.sh

# Creates:
#  python packages from ./requirements.txt
#  /tf/code/src with src
#  /tf/results for mounting most dir
#  User with home directory and USER:GROUP matching ours for dataset caches

########
# Environment

# Image for GPU works with or without GPU.
IMAGE=tensorflow/tensorflow:2.2.0-gpu
#IMAGE=tensorflow/tensorflow:2.3.0rc1-gpu
#IMAGE=tensorflow/tensorflow:2.2.0-gpu-jupyter

TAG=mr-tf

#########
# Build image from Dockerfile string
docker build --tag $TAG  --file - . <<EOF
# From Tensorflow image
FROM $IMAGE

# Upgrade pip
RUN pip install --no-cache-dir --upgrade pip setuptools \\
  && pip --version

# Install requirements
COPY requirements.txt /tmp/
RUN pip install --no-cache-dir --requirement /tmp/requirements.txt \
   && pip --version


# Add USER:GROUP, using our uid:gid, with standard home directory.
RUN (getent group $(id -g) || groupadd --gid $(id -g) $USER) \
  && useradd --uid  $(id -u) --gid  $(id -g) --create-home  $USER

# Make /tf owned by us
RUN mkdir /tf \
  && mkdir /tf/code \
  && mkdir /tf/results \
  && chown -R $(id -u):$(id -g) /tf

# Copy code
COPY --chown=$(id -u):$(id -g) . /tf/code

WORKDIR /tf/code/src
USER $USER


EOF

# TODO
#VOLUME /tf/results

# old RUN pip install torch

