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

Provides API so client does not need to know internals. See model/README.md.

# Internal

Stores data as:
  cnn.conf:  shape of data
  train.conf:  trim, obscure, repeat, epochs
  log_train.txt:  with general data after training finishes
  models<repeat>/
    log_train.txt:  accuracy and confidence values
    model_all_pixel:  model trained on full image
    model_ig_tl_r_c:  models image grid top left row col on obscured images
"""

import configparser
from contextlib import contextmanager, redirect_stdout
import os
import os.path

import model.factory

# Top Models store base
DEFAULT_STORE_BASE = 'store_base'
"""Default store name where all models are stored. Likely under RESULTS_BASE"""

# Training parameters
DEFAULT_TRIM = None
DEFAULT_REPEATS = 1
DEFAULT_EPOCHS = 1
DEFAULT_OBSCURE = 8

DEFAULT_TRIM_GTSRB = None
DEFAULT_OBSCURE_GTSRB = 8

# How many pixels are skipped per iteration
ROW_SKIP = 1
COL_SKIP = 1

def getmodelstore(store_base: str,  # Where to store or was stored
                  dataset_name: str = None, # if new
                  repeats: int = None,  # if new
                  obscure: int = None,  # if new
                  epochs: int = None,):  # if new
  """Factory for model store."""
  return ModelStore(store_base, dataset_name=dataset_name, obscure=obscure,
                    epochs=epochs, repeats=repeats)

class ModelStore(object):
  """Top level access to and creation of models.

  Encapsulates set of models trained on some data; creation and later access.

  Access class to sets of trained models, and models to create and store them.

  Creator:
  Gives dataset name,

  Given:
  * dataset name, and directry: allows storing trained models
  * directory: provides access to trained models stored there, and data sets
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

  def getblankmodel(self, save=True): # -> keras.Model:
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


###
# Internal storage details

# CNN
_CNN_NAME = 'LeNet'  # Model 'BN' is not suited for small training sets.

_GTSRB_CNN_NAME = 'gtsrb_cnn' # We only use one so far, but in case

# Path names

_MODELS_DIR = 'models'
"""Under store base: Default name for models saved, a dir as it's many files."""

_MODELS = os.path.join(DEFAULT_STORE_BASE, _MODELS_DIR)
"""The default saved models dir. Likely a symlink to a more complex name.
   So ../results/models/models/"""

_CONF = "model.conf"
"""Under models dir: train config file."""

_REPS_DIR = 'models{rep}'
"""Under models dir: directories with each experiment repetitions results.
   So ../results/models/models_<timestamp>_<args>/models0/"""

# Under Models Rep
_ALL_PIXEL = 'model_all_pixel'
"""Under models rep: model trained on all pixels"""

_OBSCURE = "model_ig_tl_{row}_{col}" # tl = top left row and column  # OLD
"""Under models rep: model trained with one area obscured."""

_SPARSE = "model_sp_tl_{row}_{col}" # tl = top left row and column   # NEW
"""Under models rep: model trained with random areas sparse, in a range."""
