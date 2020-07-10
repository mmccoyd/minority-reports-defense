# Convert pretrained PyTorch model to TF model

https://github.com/nerox8664/pytorch2keras/blob/master/tests/models/vgg11.py
https://github.com/pytorch/vision/blob/master/torchvision/models/vgg.py


# Pretrained PyTorch Models

https://pytorch.org/docs/stable/torchvision/models.html#id2

"All pre-trained models expect input images normalized in the same way, i.e. mini-batches of 3-channel RGB images of shape (3 x H x W), where H and W are expected to be at least 224. The images have to be loaded in to a range of [0, 1] and then normalized using mean = [0.485, 0.456, 0.406] and std = [0.229, 0.224, 0.225]. You can use the following transform to normalize:"

PyTorch uses bias in conv (despite having BN) so we need to as well.


# Converter
https://github.com/nerox8664/pytorch2keras


# 