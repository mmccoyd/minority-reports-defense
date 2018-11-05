#! /bin/sh

# Start docker tf image, load extra packages, stay so can run commands

# run docker tensorflow with our directories
docker run \
			 --runtime=nvidia \
			 -it \
			 --rm \
			 --volume /home/areadef:/home/areadef \
			 tensorflow/tensorflow:1.10.1-gpu-py3 bash

# Then install needed packages, and leave running.
pip install  --upgrade pip keras==2.2.0 imageio
