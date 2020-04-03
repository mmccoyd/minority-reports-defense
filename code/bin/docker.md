#! /bin/sh



# TF / docker basics


https://www.tensorflow.org/install/docker
Confirm GPU
docker run --gpus all --rm nvidia/cuda nvidia-smi


# Our stuff



# Start docker tf image, load extra packages, stay so can run commands

For driver
https://www.tensorflow.org/install/docker

export PYTHONPATH=/home/venvtf15/lib/


# First create venv in ~mmccoyd/venv/tf15
# Then install needed packages, and leave running.
# pip3 install  --upgrade pip
# pip3 install tensorflow==1.15.0
# pip3 install pyyaml scipy  pandas 


# run docker tensorflow with our directories

# On host
mkdir        /tmp/.keras/datasets

# To start docker
docker run \
       \
       -u $(id -u):$(id -g) \
       --gpus all  \
       --interactive \
       --tty \
       \
       --mount type=bind,src=/home/areadef,dst=/home/areadef \
       --mount type=bind,src=/tmp/.keras/datasets,dst=/tmp/.keras/datasets \
       \
       --workdir=/home/areadef \
       --rm \
       \
       --hostname=tfhost \
       --name=tfhost \
       \
       mr-tf \
       bash

# options to consider
#       --runtime=nvidia \
       --mount type=bind,src=/home/mmccoyd/venv/tf21,dst=/home/venvtf21 \
       --mount type=bind,src=/home/venvdocker,dst=/home/venvdocker \
       --mount type=bind,src=/tmp/.keras/datasets,dst=/tmp/.keras/datasets \

       tensorflow/tensorflow:2.1.0-gpu-py3 \
# --readonly for mount
# --expose for ports
# --network


# --memory 7G

