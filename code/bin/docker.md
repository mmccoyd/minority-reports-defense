#! /bin/sh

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

					-u $(id -u):$(id -g) \
       --mount type=bind,src=/home/venvdocker,dst=/home/venvdocker \
	 
# run docker tensorflow with our directories
docker run \
       \
       --interactive \
       --tty \
       --mount type=bind,src=/home/areadef,dst=/home/areadef \
       --mount type=bind,src=/home/mmccoyd/venv/tf15,dst=/home/venvtf15 \
       \
       --workdir=/home/areadef \
       --rm \
       \
       --hostname=tfhost \
       --name=tfhost \
       \
       tensorflow/tensorflow:1.15.0-gpu-py3 \
       bash

# options to consider
#       --runtime=nvidia \

#1.15.0-gpu-py3
# --readonly for mount
# --expose for ports
# --network
# --gpus all    # added in api 1.40
# --memory 7G

