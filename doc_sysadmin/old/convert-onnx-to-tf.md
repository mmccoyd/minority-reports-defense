# To get ONNX model into tensorflow format
# THIS WAS NOT THE BEST WAY

- ONNX docker image
https://github.com/onnx/onnx-docker/tree/master/onnx-ecosystem


# ONNX docker image with converters TO onnx
```
docker pull onnx/onnx-ecosystem
docker run -p 8888:8888 onnx/onnx-ecosystem
```
browse to: http://127.0.0.1:8888/?token=RANDOMSTRINGHERE


# From Onnx
https://github.com/onnx/onnx-tensorflow

Can use by:
- run onnx
- mount some folder
- pip this package
- run
---???


Run docker image
```
docker run -p 8888:8888 \
  --mount type=bind,src=/tmp/tensor,dst=/tmp/tensor \
  onnx/onnx-ecosystem
```

usage: onnx-tf [-h] --infile INFILE --outfile OUTFILE [--device DEVICE]
               [--strict STRICT] [--logging_level LOGGING_LEVEL]


In new cell
```
ls -la /tmp/tensor
pip install onnx-tf
!onnx-tf convert \
  --infile /tmp/tensor/vgg16-bn-7.onnx \
  --outfile /tmp/tensor/vgg16-bn-7.pb



```



# ONNX Model Zoo

https://github.com/onnx/models/tree/master/vision/classification/vgg

# Convert tutorial
https://github.com/onnx/tutorials/blob/master/tutorials/PytorchTensorflowMnist.ipynb


# Pytourch to Keras
https://pypi.org/project/pytorch2keras/