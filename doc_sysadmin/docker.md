# Adding to docker image

How to get our requirements packages into tensorflow docker image.

# Docker terms

- image: immutable. 
- container: instance of image


# General docker commands

https://docs.docker.com/engine/reference/commandline/docker/


Ephemeral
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

# Listing images
docker run --rm -v /var/run/docker.sock:/var/run/docker.sock nate/dockviz images -t -l