# Adding to docker image

How to get our requirements packages into tensorflow docker image.

# Terms

- Image: immutable. 
- Container: instance of image


# General docker commands

https://docs.docker.com/engine/reference/commandline/docker/


# Manage images

docker run --rm -v /var/run/docker.sock:/var/run/docker.sock nate/dockviz images -t -l


docker images -a
docker images -f dangling=true

docker image prune 

# Basic tests
