
# Basics

Notebook server root is /tf, with /tf/notebooks and /tf/tensorflow-tutorials.


# Examples

Serve notebooks from a host dir.

```
docker run -it --rm \
  -p 127.0.0.1:8888:8888 \
  --mount type=bind,src=/Users/$USER/notebooks,dst=/tf/notebooks \
  --name test-tf \
  mr-tf22 
```

%tensorflow/tensorflow:2.2.0-jupyter