# Docker run command use

docker run \
       \
       -u $(id -u):$(id -g) \
       --gpus all  \
       --interactive \
       --tty \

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


--rm   remove container when exit

Ports
-p 127.0.0.1:80:8080  internal 8080 exposed as localhost:80
-p 80:8080  internal 8080 exposed externally as 80 as Docker does own iptables


Environment
--env -e

Mount
--mount type=bind,src=/Users/$USER/notebooks,dst=/tf/notebooks


Volumes Depricated
-v --read-only
 -v /host/dir:/container/dir

Working Dir
-w /container/dir
