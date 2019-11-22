#! /bin/sh

# Start docker tf image, load extra packages, stay so can run commands

# First create venv in ~mmccoyd/venv/tf15
# Then install needed packages, and leave running.
# pip3 install  --upgrade pip
# pip3 install tensorflow==1.15.0
# pip3 install pyyaml scipy  pandas 


# run docker tensorflow with our directories
docker run \
       -u $(id -u):$(id -g) \
       \
       --interactive \
       --tty \
       --mount type=bind,src=/home/mmccoyd/venv/tf15,dst=/home/venv/tf15 \
       --mount type=bind,src=/home/areadef,dst=/home/areadef \
       \
       --workdir=/home/areadef \
       --rm \
       \
       --hostname=tfhost \
       --name=tfhost \
       \
       tensorflow/tensorflow:1.15.0-py3 \
       bash

# options to consider
#       --runtime=nvidia \

#1.15.0-gpu-py3
# --readonly for mount
# --expose for ports
# --network
# --gpus all    # added in api 1.40
# --memory 7G

