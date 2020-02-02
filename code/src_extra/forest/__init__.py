## Copyright (C) 2017-2018, Steven Chen <scchen@berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
API for training sklearn Random Forest models on output
predictions from the Model package.
"""

from forest.foreststore import ForestStore
from forest.forest import Forest

def create_forest(store_in: str, load_from: str=None):
  """
  Return Forest instance from ForestStore and the given pickle file path.

  Example usage:
    Generate metrics to input into the random forest:
      factory = metrics.create_factory()
      factory.add(data_name, full_net_preds, grid_preds, perm, true, is_attack)
      data = factory.get_datasets()

    Create and train a new Forest model:
      random_forest = forest.create_forest('../../results/forests')
      # random_forest.train_experiment(data, prop_training=0.9, rep=0)
         --> train and evaluate
      # random_forest.train_experiment(data, prop_training=0.9) --> just train

    Load a previously trained Forest model:
      random_forest = forest.create_forest('../../results/forests',
                                       '../../results/forests/exp1/forest.pkl')

    Predict whether data is attack or validation images:
      regressions = random_forest.test(data)
      predictions = np.round(regressions)

    Evaluate the Forest model on a dataset:
      random_forest.test_experiment(data, rep=0)

  :param store: instance of ForestStore where model will store pickles & results
  :param load_from: path to load Forest from
  :return:
  """
  store = ForestStore(store_in)
  return Forest(store=store, load_from=load_from)
