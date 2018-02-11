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
from contextlib import contextmanager, redirect_stdout
import os

from config import MODEL_CONF, MODELS_REPS_DIR, MODEL_ALL_PIXELS, MODEL_OBSCURE
import model.factory

class ModelStore(object):
  """Top level access to and creation of models.
  """
  # pylint: disable=too-many-instance-attributes

  def __init__(self,
               directory: str,  # Where to store or was stored
               dataset: str,  # What to create or recreate
               obscure: int = None,  # if new
               epochs: int = None,  # if new
               repeats: int = None,  # if new
              ):
    """
    Args:
        directory: e.g. 'MNIST_Monday_trim700_r2_ep1', './models', './exps', '.'
        dataset: 'MNIST'
    """
    # pylint: disable=too-many-arguments
    # Where
    self.dir = directory
    # Helper attributes for creating sub paths.
    self.all_pixel_fmt = os.path.join(self.dir,
                                      MODELS_REPS_DIR, MODEL_ALL_PIXELS)
    self.obscure_fmt = os.path.join(self.dir,
                                    MODELS_REPS_DIR, MODEL_OBSCURE)
    # What
    self.dataset = dataset
    # How many
    self.obscure = obscure
    self.epochs = epochs
    self.repeats = repeats
    if obscure is not None:
      self.saveparams(obscure, epochs, repeats)
    else:
      self.loadparams()
    # State
    self.current_rep = 0
    self.cnn_logit = None
    self.models_reps_dir = None


  def saveparams(self, obscure, epochs, repeats) -> None:
    """Save parameters of experiment."""
    cfg = configparser.ConfigParser()
    cfg['Train'] = {'obscure': str(obscure),
                    'repeats': str(repeats),
                    'epochs': str(epochs),}
    with open(os.path.join(self.dir, MODEL_CONF), 'w') as configfile:
      cfg.write(configfile)

  def loadparams(self) -> None:
    cfg = configparser.ConfigParser()
    with open(os.path.join(self.dir, MODEL_CONF), 'r') as configfile:
      cfg.read_file(configfile)
    self.obscure = cfg['Train'].getint('obscure')
    self.epochs = cfg['Train'].getint('epochs')
    self.repeats = cfg['Train'].getint('repeats')

  def getnewmodel(self, save=True):
    """Return new CNN, optionally after storing initial weights."""
    self.cnn_logit = model.factory.make(self.dataset,
                                        initial_weights_dir=self.dir)
    if save:
      self.cnn_logit.save_initialweights()
    return self.cnn_logit

  @contextmanager
  def create_repetition(self, rep: int):
    """Create storage for next experiment repetition. Redirect stdout there."""
    self.current_rep = rep
    self.models_reps_dir = os.path.join(
      self.dir, MODELS_REPS_DIR.format(rep=self.current_rep))
    os.makedirs(self.models_reps_dir, exist_ok=True)

    with open(os.path.join(self.models_reps_dir, 'train_log.txt'), 'w') as f:
      with redirect_stdout(f):
        yield

  def save_model(self, row: int = None, col: int = None,
                 all_pixels: bool = False):
    """Save model based on obscure location, under current repetition.

    Pass row and column, or set all_pixels true.
    """
    if all_pixels:
      save_name = self.all_pixel_fmt.format(rep=self.current_rep)
    else:
      save_name = self.obscure_fmt.format(rep=self.current_rep,
                                          row=row, col=col)
    self.cnn_logit.save_weights(save_name)

  def load_model(self, rep: int,
                 row: int = None, col: int = None, all_pixels=False):
    """Load self.model with weights trained with full or obscure images.

    Pass row and column, or set all_pixels true.
    """
    if all_pixels:
      save_name = self.all_pixel_fmt.format(rep=rep)
    else:
      save_name = self.obscure_fmt.format(rep=rep, row=row, col=col)
    self.cnn_logit.load_weights(save_name)
