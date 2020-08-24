## Copyright (C) 2017-2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Model store to manage trained models."""

import configparser
from contextlib import contextmanager, redirect_stdout
import importlib
import os

import tensorflow as tf

try: # import plot_model if have pydot and graphviz packages, and graphviz exe
  import pydot # pylint: disable=unused-import
  from tensorflow.keras.utils import plot_model
except ImportError: # otherwise define as no-op
  print('No pydot package, so not model plots.')
  def plot_model(*args, **kwargs):
    """Do nothing. Ignore args and kwargs."""
    del args, kwargs # Unused

LOG = 1  # 0-none, 1-info, 2-debug TODO move to a log config.

"""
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

def dynamic_import(abs_module_path, class_name):
  """Import module, get class from it, return class."""
  module_object = importlib.import_module(abs_module_path)
  target_class = getattr(module_object, class_name)
  return target_class

class ModelStore(object):
  """Top level create/retrieve of models, on some data.

  * 'Model' as in just the layers with learned weights.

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
               client_model_name: str = None, # if new
               input_size: int = None,  # if new
               repeats: int = None,  # if new
               occlude: int = None,  # if new
               epochs: int = None,  # if new
              ):
    """
    Stores and saves args, or loads them from store_base.

    Args:
    - store_base: e.g. 'MNIST_Mon_trim700_r2_ep1', './models', './exps', '.'
    - client_model_name:  e.g. 'client_base.mnist.deotte.DeotteConvPoolSparse'
    - input_size: pixels one side of square image. For resolution choice.
       if None, will reopen existing model
    """
    # pylint: disable=too-many-arguments

    if LOG >= 1:
      print('Model store store_base:', store_base, flush=True)

    # Where stored
    self.store_base = store_base

    # Helper attributes for creating sub paths.
    self.sparse_fmt = os.path.join(self.store_base, _REPS_DIR, _SPARSE)
    # Store args if new
    if client_model_name:
      self.client_model_name = client_model_name
      self.input_size = input_size
      self.repeats = repeats
      self.epochs = epochs
      self.occlude = occlude
      self._saveparams()
    # Load if existing
    else:
      self._loadparams()

    # Extract from client_class_name
    parts = self.client_model_name.split('.')
    self.dataset = parts[1]
    self.client_module = '.'.join(parts[:-1])
    self.client_class = parts[-1]

    # Init state
    self.current_rep = 0
    self.model = None
    self.models_reps_dir = None

    if LOG >= 1:
      print(f'Model store {self.client_model_name} reps: {self.repeats}',
            flush=True)

  def _saveparams(self) -> None:
    """Save parameters of experiment."""
    cfg = configparser.ConfigParser()
    cfg['Train'] = {'client_model_name': self.client_model_name,
                    'input_size': str(self.input_size),
                    'repeats': str(len(self.repeats)),
                    'epochs': str(self.epochs),
                    'occlude': str(self.occlude),}
    with open(os.path.join(self.store_base, _CONF), 'w') as configfile:
      cfg.write(configfile)

  def _loadparams(self) -> None:
    cfg = configparser.ConfigParser()
    with open(os.path.join(self.store_base, _CONF), 'r') as configfile:
      cfg.read_file(configfile)
    self.client_model_name = cfg['Train'].get('client_model_name')
    self.input_size = cfg['Train'].getint('input_size')
    self.repeats = cfg['Train'].getint('repeats')
    self.epochs = cfg['Train'].getint('epochs')
    self.occlude = cfg['Train'].getint('occlude')

  def getblankmodel(self): # -> keras.Model:
    """Return blank CNN."""
    client_class_obj = dynamic_import(self.client_module, self.client_class)
    print(f'Model store get blank model: {client_class_obj}')
    self.model = client_class_obj(self.input_size)

    if LOG >= 1:
      print('\nClient Model (returning from model store)')
      self.model.summary(line_length=130, positions=[.33, .7, .8, 1.])
      self.plot_model()
    return self.model

  @contextmanager
  def create_repetition(self, rep: int): # -> None, yields
    """Create storage for next experiment repetition. Redirect stdout there."""
    self.current_rep = rep
    self.models_reps_dir = os.path.join(
      self.store_base, _REPS_DIR.format(rep=self.current_rep))
    os.makedirs(self.models_reps_dir, exist_ok=True)

    with open(os.path.join(self.models_reps_dir, 'log_train.txt'), 'w') as out:
      with redirect_stdout(out):
        yield

  def save_model(self) -> None:
    """Save model under current repetition."""
    save_name = self.sparse_fmt.format(rep=self.current_rep)

    # manually create folders so tensorflow saves properly on Windows
    os.mkdir(save_name)
    os.mkdir(os.path.join(save_name, "variables"))

    self.model.save(save_name, save_format='tf')
    if LOG >= 2:
      self.model.summary()
      self.plot_model()

  def load_model(self, rep: int=0, compile=True) -> None:
    """Load self.model with weights trained with occlude images."""
    # pylint: disable=redefined-builtin # pylint seems confused on compile arg
    save_name = self.sparse_fmt.format(rep=rep)
    self.model = tf.keras.models.load_model(save_name, compile=compile)
    # Can't debug print summary as  need to give it an image first so it builds.

  def plot_model(self):
    """Plot model as png to savedir."""
    path = os.path.join(
      self.models_reps_dir if self.models_reps_dir else self.store_base,
      'model_graph.png')
    plot_model(self.model, to_file=path, show_shapes=True)

  def __repr__(self):
    return (f'Model store:\n'
            f'  Dataset: {self.dataset}\n'
            f'  Reps: {self.repeats}, epochs: {self.epochs}'
            f', occlude: {self.occlude}\n'
            f'  Current rep: {self.current_rep}\n'
            f'    model: {self.client_class}\n'
            f'    reps dir: {self.models_reps_dir}\n'
            f'  Storebase: {self.store_base}\n')


_CONF = "model.conf"
"""Under models dir: train config file."""

_REPS_DIR = 'models{rep}'
"""Under models dir: directories with each experiment repetitions results.
   So ../results/models/models_<timestamp>_<args>/models0/"""

# Under Models Rep
_SPARSE = "model_occlude"
"""Under models rep: model trained with random areas sparse."""
