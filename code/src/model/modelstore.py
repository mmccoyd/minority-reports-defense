## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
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
import os.path

from keras import Model # for typing

import model
import model.factory

class ModelStore(object):
  """Top level access to and creation of models.
  """
  # pylint: disable=too-many-instance-attributes

  def __init__(self,
               store_base: str,  # Where to store or was stored
               dataset_name: str = None,  # From data_store, if new or reopen
               repeats: int = None,  # if new
               obscure: int = None,  # if new
               epochs: int = None,  # if new
              ):
    """
    Args:
        store_base: e.g. 'MNIST_Mon_trim700_r2_ep1', './models', './exps', '.'
        dataset_name: 'MNIST'  if None, will reopen existing model at data_store
    """
    # pylint: disable=too-many-arguments
    # Where
    self.store_base = store_base
    # Helper attributes for creating sub paths.
    self.all_pixel_fmt = os.path.join(self.store_base,
                                      model._REPS_DIR, model._ALL_PIXEL)
    self.sparse_fmt = os.path.join(self.store_base,
                                   model._REPS_DIR, model._SPARSE)
    # What
    self.dataset_name = dataset_name

    # Optionally how many, if this is a new store
    self.repeats = repeats
    self.epochs = epochs
    self.obscure = obscure

    if repeats is not None:
      self.saveparams(repeats, epochs, obscure)
    else:
      self.loadparams()
    # State
    self.current_rep = 0
    self.cnn_logit = None
    self.models_reps_dir = None


  def saveparams(self, repeats, epochs, obscure) -> None:
    """Save parameters of experiment."""
    cfg = configparser.ConfigParser()
    cfg['Train'] = {'repeats': str(repeats),
                    'epochs': str(epochs),
                    'obscure': str(obscure),}
    with open(os.path.join(self.store_base, model._CONF), 'w') as configfile:
      cfg.write(configfile)

  def loadparams(self) -> None:
    cfg = configparser.ConfigParser()
    with open(os.path.join(self.store_base, model._CONF), 'r') as configfile:
      cfg.read_file(configfile)
    self.repeats = cfg['Train'].getint('repeats')
    self.epochs = cfg['Train'].getint('epochs')
    self.obscure = cfg['Train'].getint('obscure')

  def getblankmodel(self, save=True) -> Model:
    """Return blank CNN, optionally after storing initial weights."""
    self.cnn_logit = model.factory.make(
      self.dataset_name,
      # TODO FIX save=False,  causing main_attack to save conf_file in src/
      # TODO FIX conf_file=os.path.join(self.store_base, model._CNN_CONF),
      initial_weights_dir=self.store_base)
    if save:
      self.cnn_logit.save_initialweights()
    return self.cnn_logit

  @contextmanager
  def create_repetition(self, rep: int): # -> None, yields
    """Create storage for next experiment repetition. Redirect stdout there."""
    self.current_rep = rep
    self.models_reps_dir = os.path.join(
      self.store_base, model._REPS_DIR.format(rep=self.current_rep))
    os.makedirs(self.models_reps_dir, exist_ok=True)

    with open(os.path.join(self.models_reps_dir, 'log_train.txt'), 'w') as f:
      with redirect_stdout(f):
        yield

  def save_model(self, row: int = None, col: int = None,
                 all_pixels: bool = False) -> None:
    """Save model based on obscure location, under current repetition.

    Pass row and column, or set all_pixels true.
    Row, col define region of image model is trained for.
    It could be just exactly that location, if model trained for one obscure,
    or a range starting there, if model trained for range of obscures.
    """
    if all_pixels:
      save_name = self.all_pixel_fmt.format(rep=self.current_rep)
    else:
      save_name = self.sparse_fmt.format(rep=self.current_rep,
                                         row=row, col=col)
    self.cnn_logit.save_weights(save_name)

  def load_model(self, rep: int,
                 row: int = None, col: int = None, all_pixels=False) -> None:
    """Load self.model with weights trained with full or obscure images.

    Pass row and column, or set all_pixels true.
    """
    if all_pixels:
      save_name = self.all_pixel_fmt.format(rep=rep)
    else:
      save_name = self.sparse_fmt.format(rep=rep, row=row, col=col)
    self.cnn_logit.load_weights(save_name)
