## Copyright (C) 2017, 2018, 2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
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
  train.conf:  trim, occlude, repeat, epochs
  log_train.txt:  with general data after training finishes
  models<repeat>/
    log_train.txt:  accuracy and confidence values
    model_all_pixel:  model trained on full image
    model_occlude:  model trained with with random occlude areas
"""

import configparser
from contextlib import contextmanager, redirect_stdout
import os
import os.path

try: # import plot_model if not on server
  import pydot
  from tensorflow.keras.utils import plot_model
except ImportError: # otherwise define as no-op
  def plot_model(*_args, **_kwargs):
    pass

import pandas as pd

import model.factory

# Top Models store base
DEFAULT_STORE_BASE = 'store_base'
"""Default store name where all models are stored. Likely under RESULTS_BASE"""

# Training parameters
DEFAULT_TRIM = None
DEFAULT_REPEATS = 1
DEFAULT_EPOCHS = 1
DEFAULT_OCCLUDE = 8

DEFAULT_TRIM_GTSRB = None
DEFAULT_OCCLUDE_GTSRB = 12

# How many pixels are skipped per iteration
ROW_SKIP = 1
COL_SKIP = 1

DEBUG = True

def getmodelstore(store_base: str,  # Where to store or was stored
                  dataset_name: str = None, # if new
                  repeats: int = None,  # if new
                  occlude: int = None,  # if new
                  epochs: int = None,):  # if new
  """Factory for model store."""
  return ModelStore(store_base, dataset_name=dataset_name, occlude=occlude,
                    epochs=epochs, repeats=repeats)

class ModelStore(object):
  """Top level create/retrieve of models, on some data.

  * Create with location and meta data
  * Retrieve with location

  Meta data:
  * Data set name: MNIST, MNIST_TINY, ...
  * Obscure area size: None, 4, 8, ...
  * Epochs: 1, 3, ...
  * Repeats of training experiment: 1, ...
  """
  # pylint: disable=too-many-instance-attributes

  def __init__(self,
               store_base: str,  # Where to/was store(d)
               dataset_name: str = None,  # if new
               repeats: int = None,  # if new
               occlude: int = None,  # if new
               epochs: int = None,  # if new
              ):
    """
    Args:
        store_base: e.g. 'MNIST_Mon_trim700_r2_ep1', './models', './exps', '.'
        dataset_name: 'MNIST'  if None, will reopen existing model
    """
    # pylint: disable=too-many-arguments

    if DEBUG:
      print('Model store', store_base, flush=True)

    # Where stored
    self.store_base = store_base

    # Helper attributes for creating sub paths.
    self.all_pixel_fmt = os.path.join(self.store_base,
                                      model._REPS_DIR, model._ALL_PIXEL)
    self.sparse_fmt = os.path.join(self.store_base,
                                   model._REPS_DIR, model._SPARSE)
    # Store args if new
    if dataset_name:
      self.dataset_name = dataset_name
      self.repeats = repeats
      self.epochs = epochs
      self.occlude = occlude
      self._saveparams()
    # Load if existing
    else:
      self._loadparams()

    # Init state
    self.current_rep = 0
    self.cnn_logit = None
    self.models_reps_dir = None

    if DEBUG:
      print('Model store:', self.dataset_name, self.repeats, flush=True)

  def _saveparams(self) -> None:
    """Save parameters of experiment."""
    cfg = configparser.ConfigParser()
    cfg['Train'] = {'dataset': self.dataset_name,
                    'repeats': str(self.repeats),
                    'epochs': str(self.epochs),
                    'occlude': str(self.occlude),}
    with open(os.path.join(self.store_base, model._CONF), 'w') as configfile:
      cfg.write(configfile)

  def _loadparams(self) -> None:
    cfg = configparser.ConfigParser()
    with open(os.path.join(self.store_base, model._CONF), 'r') as configfile:
      cfg.read_file(configfile)
    self.dataset_name = cfg['Train'].get('dataset')
    self.repeats = cfg['Train'].getint('repeats')
    self.epochs = cfg['Train'].getint('epochs')
    self.occlude = cfg['Train'].getint('occlude')

  def getblankmodel(self): # -> keras.Model:
    """Return blank CNN."""
    self.cnn_logit = model.factory.make(self.dataset_name,
                                        store_base=self.store_base)
    # TODO FIX save=False,  causing main_attack to save conf_file in src/
    # TODO FIX conf_file=os.path.join(self.store_base, model._CNN_CONF),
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

  def save_model(self, history, all_pixels: bool = False) -> None:
    """Save model and training histroy, under current repetition."""
    if all_pixels:
      save_name = self.all_pixel_fmt.format(rep=self.current_rep)
    else:
      save_name = self.sparse_fmt.format(rep=self.current_rep)

    self.cnn_logit.save_weights(save_name, save_format='h5')
    with open(save_name + '.txt', 'w') as out:
      out.write('# Keras train history for each epoch.\n')
      pd.DataFrame(history.history)[sorted(history.history)].to_string(
        out, index=False)

  def load_model(self, rep: int, all_pixels=False) -> None:
    """Load self.model with weights trained with full or occlude images."""
    if all_pixels:
      save_name = self.all_pixel_fmt.format(rep=rep)
    else:
      save_name = self.sparse_fmt.format(rep=rep)
    self.cnn_logit.load_weights(save_name)

  def plot_model(self, model, file_name):
    """Plot model as png to savedir."""
    plot_model(model, to_file=os.path.join(self.store_base, file_name),
               show_shapes=True)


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

# _OCCLUDE = "model_ig_tl_{row}_{col}" # tl = top left row and column  # OLD
# """Under models rep: model trained with one area occluded."""

_SPARSE = "model_occlude"
"""Under models rep: model trained with random areas sparse."""
