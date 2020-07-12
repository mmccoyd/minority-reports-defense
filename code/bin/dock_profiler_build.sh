# Create image for profiler, with TF, TB, TB-plugin-profiler, and profiler.

# Usage:
#  code % ./bin/dock_profiler_build.sh

# Creates:
#  python packages from ./requirements.txt
#  User with home directory and USER:GROUP matching ours

########
# Environment

# Image for GPU works with or without GPU.
# TF image seems to include tensorboard
TF_IMAGE=tensorflow/tensorflow:2.2.0-gpu
TF_IMAGE=tensorflow/tensorflow:2.3.0rc1-gpu
#TF_IMAGE=tensorflow/tensorflow:2.2.0-gpu-jupyter

TAG=tf-profiler

PIP_INSTALL='pip install --no-cache-dir --upgrade'

git clone https://github.com/tensorflow/profiler.git ~/.local/profiler

#########
# Build image from Dockerfile string
docker build --tag $TAG  --file - . <<EOF
# From Tensorflow image
FROM $TF_IMAGE

# Upgrade pip
RUN $PIP_INSTALL pip setuptools \\
  && pip --version

# Install requirements
RUN $PIP_INSTALL tensorboard tensorboard-plugin-profile \
   && pip --version

# Add USER:GROUP, using our uid:gid, with standard home directory.
RUN (getent group $(id -g) || groupadd --gid $(id -g) $USER) \
  && useradd --uid  $(id -u) --gid  $(id -g) --create-home  $USER

# Make /tf owned by us
RUN mkdir /tf \
  && mkdir /tf/code \
  && mkdir /tf/results \
  && mkdir /tf/profiler \
  && chown -R $(id -u):$(id -g) /tf

WORKDIR /tf/profiler

USER $USER
CMD /bin/bash

EOF

# TODO
#VOLUME /tf/results

# Then run
# python ~/.local/profiler/install_and_run.py --envdir=. --logdir=~/.local/profiler/demo

