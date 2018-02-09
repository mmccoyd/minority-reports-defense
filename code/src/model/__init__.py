## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Access to untrained and trained models.

Untrained Keras models for different datasets, and factory providing them.

Our models add:
- image_size, num_channels, and num_labels for Carlini attack
- inputshape and cnn_name
- model.predict(data) for Carlini attack

Stores data as:
  log_train.txt:  with general data
  cnn.conf:  shape of data
  train.conf:  trim, obscure, repeat, epochs
  models<repeat>/
    log_train.txt:  accuracy and confidence values
    model_all_pixels:  model trained on full image
    model_if_tl_x_y:  models trained on obscured images

Provides API so client does not need to know that:


"""

from model.modelstore import ModelStore

def getmodelstore(directory: str,  # Where to store or was stored
                  dataset: str,    # What to create or recreate
                  obscure: int = None,  # if new
                  epochs: int = None,  # if new
                  repeats: int = None,):  # if new
  """Factory for model store."""
  return ModelStore(directory,
                    dataset=dataset, obscure=obscure,
                    epochs=epochs, repeats=repeats)
