## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.
# Copyright 2019 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
# from https://keras.io/api/applications/#available-models

"""Discover EfficientNet is using wrong preprocess. Need imagenet_utils."""


from tensorflow.keras.preprocessing import image
import numpy as np
from tensorflow.keras.applications import imagenet_utils

from tensorflow.keras.applications import resnet50, vgg16, efficientnet

#mdl, pre, decode = resnet50.ResNet50, resnet50.preprocess_input, resnet50.decode_predictions
#mdl, pre, decode = vgg16.VGG16, vgg16.preprocess_input, vgg16.decode_predictions
mdl, pre, decode = efficientnet.EfficientNetB0, efficientnet.preprocess_input, efficientnet.decode_predictions

model = mdl()

IMG_PATH = 'client_model/imagenette/elephant.jpg'

img = image.load_img(IMG_PATH, target_size=(224, 224))
print(type(img)) # PIL.Image

x = image.img_to_array(img)
print(type(x), x.dtype, x.min(), x.mean(), x.max())

x = np.expand_dims(x, axis=0)
x = pre(x)
print(type(x), x.dtype, x.min(), x.mean(), x.max())

x = imagenet_utils.preprocess_input(x, mode='caffe')
#x = x - 127
print(type(x), x.dtype, x.min(), x.mean(), x.max())

preds = model.predict(x)
# decode the results into a list of tuples (class, description, probability)
# (one such list for each sample in the batch)
print('Predicted:', decode(preds, top=3)[0])
# Predicted: [(u'n02504013', u'Indian_elephant', 0.82658225), (u'n01871265', u'tusker', 0.1122357), (u'n02504458', u'African_elephant', 0.061040461)]
