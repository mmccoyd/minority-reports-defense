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

       -u 1000:1000 \

       --mount type=bind,src=/home/venvdocker,dst=/home/venvdocker \
	 
# run docker tensorflow with our directories
docker run \
       \
       -u $(id -u):$(id -g) \
       --gpus all  \
       --interactive \
       --tty \
       --mount type=bind,src=/home/areadef,dst=/home/areadef \
       --mount type=bind,src=/home/mmccoyd/venv/tf21,dst=/home/venvtf21 \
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

       tensorflow/tensorflow:2.1.0-gpu-py3 \
# --readonly for mount
# --expose for ports
# --network


# --memory 7G

