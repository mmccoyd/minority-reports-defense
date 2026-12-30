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


# run docker tensorflow with our directories

# On host
mkdir        /tmp/.keras/datasets


