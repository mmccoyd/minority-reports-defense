# Create notebook server container with Minority Report requirements and code.

# Create with:
#   code %  docker build --tag mr-tf .
#
# Run may optionally mount project code and intended results directories
# code % \
#   docker run -it -u $(id -u):$(id -g) --rm \
#   -p 127.0.0.1:8888:8888
#   --name test-tf   
#   mr-tf

#    --mount type=bind,src=$PWD/code,dst=/tf/code \
#    --mount type=bind,src=$PWD/results,dst=/tf/results \

######

# From Tensorflow Jupyter
FROM tensorflow/tensorflow:2.2.0-jupyter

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