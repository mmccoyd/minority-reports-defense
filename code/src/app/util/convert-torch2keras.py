## Copyright (C) 2019, 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Convert pytorch pretrained vgg16-bn to tensorflow and save."""

import numpy as np
from torchsummary import summary

from torch.autograd import Variable
import torch
import torchvision.models as models

from pytorch2keras.converter import pytorch_to_keras

"""
- Load PyTorch's pretrained VGG16-BN model
- Use convert util to convert to TF model. (which uses ONNX)
- Save that model

Temp stores pythorch at <home>/.cache/torch/checkpoints/vgg16_bn-6c64b313.pth
"""

SAVE_MODEL_NAME = '../../results/vgg16-bn-full-pretrained'
SIZE = (1, 3, 224, 224)


if __name__ == '__main__':

  # Get PyTorch VGG16-BN model
  mod_bn = models.vgg16_bn(pretrained=True)

  # Convert
  input_np = np.random.uniform(0, 1, SIZE)
  input_var = Variable(torch.FloatTensor(input_np))
  k_model = pytorch_to_keras(
    mod_bn,
    input_var, # Dummy but with expected shape
    # input_shapes=(3, 224, 224,), # No apparent need to override above
    # change_ordering=True, # Not needed as keras will do the switch
    verbose=True,
    name_policy='keep' # Does not seem to make a difference
  )

  print(k_model)
  k_model.summary()

  # Save
  k_model.save(SAVE_MODEL_NAME)
