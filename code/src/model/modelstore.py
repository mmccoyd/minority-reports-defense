## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Encapsulates set of models trained on some data; creation and later access.

Access class to sets of trained models, and models to create and store them.

Creator:
Gives dataset name,

Given:
 * dataset name, and directry: allows storing trained models
 * directory: provides access to trained models stored there, and data sets


"""

import configparser
import os

from config import MODELS_REPS_DIR
from config import MODEL_ALL_PIXELS, MODEL_OBSCURE
import model

# Results of each repeat
MDL_FULL_FILE = os.path.join(MODELS_REPS_DIR, MODEL_ALL_PIXELS)
MDL_FILE = os.path.join(MODELS_REPS_DIR, MODEL_OBSCURE)

class ModelStore(object):
  """Top level access to and creation of models.
  """

  def __init__(self,
               directory: str,        # Where to store or was stored
               dataset: str = None):  # dataset if new
    """
    Args:
        directory: e.g. 'MNIST_Monday_trim700_r2_ep1', './models', './exps', '.'
        dataset: 'MNIST'
    """
    self.dir = directory
    self.dataset = dataset
    self.current_rep = 0
    self.cnn_logit = None
    self.models_reps_dir = None


  def getnewmodel(self):
    """Return new CNN, after storing initial weights."""
    self.cnn_logit = model.factory(self.dataset, initial_weights_dir=self.dir)
    self.cnn_logit.save_initialweights()
    return self.cnn_logit

  def saveparams(self, obscure, repeats, epochs) -> None:
    """Save parameters of experiment."""
    cfg = configparser.ConfigParser()
    cfg['Train'] = {'obscure': str(obscure),
                    'repeats': str(repeats),
                    'epochs': str(epochs),}
    with open(os.path.join(self.dir, 'model.conf'),
              'w') as configfile:
      cfg.write(configfile)


  def create_repetition(self, rep: int) -> str:
    """Create storage for next experiment repetition."""
    self.current_rep = rep
    self.models_reps_dir = MODELS_REPS_DIR.format(rep=self.current_rep)
    os.makedirs(self.models_reps_dir, exist_ok=True)

    return self.models_reps_dir


  def save_model(self, row: int = None, col: int = None,
                 full_image: bool = False):
    """Save model based on obscure location.

    Pass row and column, or set full image true.
    """
    if full_image:
      save_name = MDL_FULL_FILE.format(rep=self.current_rep)
    else:
      save_name = MDL_FILE.format(rep=self.current_rep, row=row, col=col)
    self.cnn_logit.save_weights(save_name)
