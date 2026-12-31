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

# Modified from the TensorFlow original.
# Modifications Copyright (C) 2020 Michael McCoyd.
# The modifications are under the same Apache License, Version 2.0;
# a copy is in the LICENSE-APACHE file in the root code directory.

"""Exercise the efficientNet model on an image."""

from tensorflow.keras.preprocessing import image
import tensorflow.keras.applications.efficientnet as efficientnet_tf
import numpy as np

import client_model.imagenette.efficientnet_conv as efficientnet_mod
import client_model.imagenette.efficientnet as efficientnet

IMG_PATH = "../../data/imagenette/elephant.jpg"
TARGET_SIZE = (224, 224)

DEBUG = True

# Sparse mask
sparse = np.ones(TARGET_SIZE + (1,))
sparse = np.expand_dims(sparse, axis=0)
sparse[100:120, 100:120, 0] = 0

# Image
img = image.load_img(IMG_PATH, target_size=TARGET_SIZE)
x_in = image.img_to_array(img)
x_in = np.expand_dims(x_in, axis=0)
x_in = x_in * sparse

def run(module, inputs):
  """Run modules implementation on inputs."""
  model = module.EfficientNetB0(weights='imagenet')
  if DEBUG:
    model.summary(line_length=130, positions=[.33, .7, .8, 1.])

  preds = model.predict(inputs)

  # decode the results into a list of tuples (class, description, probability)
  print('Predicted:', module.decode_predictions(preds, top=3)[0])

if __name__ == '__main__':
  print('Ours')
  run(efficientnet_mod,
      [efficientnet_mod.preprocess_input(x_in), sparse])

  print('Normal')
  run(efficientnet_tf,
      efficientnet_tf.preprocess_input(x_in))
