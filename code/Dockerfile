# Create docker container with Minority Report requirements.

# Create with:
#   docker build -t mr-tf .
#
# Simple test run that container worked:
#   docker run -it -u $(id -u):$(id -g) --rm mr-tf

# Base
FROM tensorflow/tensorflow:2.1.0-gpu-py3

# Upgrade pip tools
RUN pip install --upgrade pip setuptools


# Rest is copy for docker example
WORKDIR /usr/src/app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# CMD: Use whatever tensorflow sets
